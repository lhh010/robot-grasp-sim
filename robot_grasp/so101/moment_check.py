"""Disambiguate equal-load scenes by validating differential weighing with moments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import differential_scale as d

differential_snapshot = d.snapshot
s,g,v,r,t = d.s,d.g,d.v,d.r,d.t
ROOT = Path("experiments/moment_check")
SEEDS = {"dev":range(9901000,9901003),"holdout":range(9900100,9900108)}
ITEMS = {"dev":(("box",36,44),("cylinder",43,50)),
         "holdout":(("box",34,42),("box",45,53),("cylinder",40,47),("cylinder",48,56))}
SCENES = ("gap","press","push")
PAIRS = ((135,28),(155,8),(135,8),(155,28))
MODES = ("visual","grid","moment")


def jobs(split):
    return [(split,a,w,h,k,m,scene,n) for k in SEEDS[split] for a,w,h in ITEMS[split]
            for scene in SCENES for m,n in PAIRS]



def simulate(job):
    args,mass = job[:-1],job[-1]
    scene = args[-1]
    m,direction = t.bench(args)
    d = mj.MjData(m)
    ids = [m.geom(k).id for k in ("desk","target","other")]
    neighbor = m.body("neighbor").id
    m.body_inertia[neighbor] *= 28/20
    m.body_mass[neighbor] = .028
    mj.mj_setConst(m,d)
    mj.mj_resetData(m,d)
    start = d.qpos[:7].copy()
    d.qpos[0] = v.CAM[0]+.21
    mj.mj_step(m,d,nstep=800)
    before = differential_snapshot(m,d)
    prior = []
    for _ in range(800):
        mj.mj_step(m,d)
        desk,_ = t.sample(m,d,*ids)
        prior.append([p[:3] for p in desk])
    d.qpos[:7] = start
    d.qvel[:6] = 0
    saved = d.qpos.copy(),d.qvel.copy()
    m.body_inertia[neighbor] *= mass/28
    m.body_mass[neighbor] = mass/1000
    mj.mj_setConst(m,d)
    d.qpos[:],d.qvel[:] = saved
    d.qacc_warmstart[:] = 0
    contacts,forces = [],[]
    for i in range(1600):
        d.xfrc_applied[neighbor,:2] = -direction*t.drive(scene,i)
        mj.mj_step(m,d)
        desk,pair = t.sample(m,d,*ids)
        forces.append(pair)
        if i==799:
            after = differential_snapshot(m,d)
        if i>=800:
            contacts.append(desk)
    return dict(args=args,before=before,prior=prior,depth=after,contacts=contacts,forces=forces,
                touching=sum(x[0]>0 for x in forces[800:]),neighbor_g=mass)



def prediction(before,after,pre,post):
    if pre is None or post is None or not 0<pre<post:
        return None
    heights = (v.CAM[2]-after.astype(float))*1000
    base = (v.CAM[2]-before.astype(float))*1000
    if (base>5).sum()<100:
        return None
    target = heights[v.PIXELS//2,v.PIXELS//2]
    neighbor = np.quantile(base[base>5],.9)
    if target<=neighbor+4:
        return None
    centers = []
    for h in (target,neighbor):
        y,x = np.where(np.abs(heights-h)<=2)
        if len(x)<100:
            return None
        p = v.world_xy(x-v.ROI,y-v.ROI,after[y,x].astype(float))
        centers.append(500*(p.min(0)+p.max(0)-2*np.array(v.CAM[:2])))
    return centers[0]+pre/post*(centers[1]-centers[0])


def center_measurements(contacts,device,seed):
    # Only the simulated hardware sees the actual grid transform.
    raw,_,_ = s.w.pack([[p[:3] for p in step] for step in contacts[t.WINDOW]])
    xy = (raw[:,:2]-v.CAM[:2])*1000
    local = (xy-device["origin"])@g.rotation(device["angle"])
    mask = np.max(np.abs(local),axis=1)<=52
    weight = raw[mask,2]
    if not weight.sum()>0:
        return None,None,None
    ids = np.clip(np.floor((local[mask]+52)/6.5).astype(int),0,15)
    cells = np.zeros((16,16))
    np.add.at(cells,tuple(ids.T),weight)
    moment = np.average(xy[mask],axis=0,weights=weight)
    fits = device["results"]["calibrated"]
    angle,lo,hi = fits[len(fits)//2]
    mean = np.average(t.c.CENTERS.reshape(-1,2),axis=0,weights=cells.ravel())
    grid = (mean+(np.array(lo)+hi)/2)@g.rotation(angle).T
    jitter = np.random.default_rng([9900,seed]).uniform(-.5,.5,2)
    return grid+jitter,moment+jitter,float((raw[:,2].sum()-weight.sum())/len(contacts[t.WINDOW]))


def verify(light,error):
    if light is not True:
        return light
    return True if error is not None and 0<=error<=1.6 else None


def evaluate(row,device):
    z = d.evaluate(row,device)
    pred = prediction(s.w.codec.decode(row["before"]),s.w.codec.decode(row["depth"]),z["pre"],z["post"])
    grid,moment,excluded = center_measurements(row["contacts"],device,row["args"][4])
    z["excluded"] = excluded
    z["prediction"] = None if pred is None else pred.tolist()
    for key,obs in (("grid",grid),("moment",moment)):
        err = None if pred is None or obs is None else float(np.linalg.norm(pred-obs))
        z[key+"_error"] = err
        z[key+"_center"] = None if obs is None else obs.tolist()
        z[key] = verify(z["visual"],err)
    return z

def summarize(cases):
    stats = {m:d.count(cases,m) for m in MODES}
    for m in ("moment","grid"):
        err = [x[m+"_error"] for x in cases if x[m+"_error"] is not None]
        stats[m]["median_mm"] = float(np.median(err)) if err else None
    return dict(n=len(cases),active=sum(x["active"] for x in cases),
                excluded=sum((x["excluded"] or 0)>5 for x in cases),**stats)


def gates(groups):
    light,heavy = groups["135_28"],groups["155_8"]
    passed = heavy["visual"]["heavy_as_light"]>0
    accepted = (not groups["all"]["moment"]["heavy_as_light"]
                and light["moment"]["light"]>=max(light["n"]/2,.7*light["visual"]["light"]))
    return passed,accepted


def analyze(rows,split,probe):
    if [(*x["args"],x["neighbor_g"]) for x in rows]!=jobs(split):
        raise ValueError("cohort mismatch")
    devices = {k:g.hardware(probe,k) for k in SEEDS[split]}
    if not all(g.valid_device(x) for x in devices.values()):
        raise ValueError("invalid calibration")
    cases = [evaluate(x,devices[x["args"][4]]) for x in rows]
    def paired(x,m,n):
        return x["args"][-2]==m and x["neighbor_g"]==n
    groups = {f"{m}_{n}":summarize([x for x in cases if paired(x,m,n)]) for m,n in PAIRS}
    groups.update(all=summarize(cases),active=summarize([x for x in cases if x["active"]]),
                  inactive=summarize([x for x in cases if not x["active"]]))
    for scene in SCENES:
        sub = [x for x in cases if x["args"][-1]==scene]
        groups[scene] = dict(summarize(sub),ever=sum(x["ever"] for x in sub))
    both = {m:sum(a[m] is True and b[m] is True for a,b in zip(cases[::4],cases[1::4],strict=True))
            for m in MODES}
    ok,candidate = gates(groups)
    ok = ok and not groups["gap"]["ever"] and all(
        groups[k]["ever"]>=groups[k]["n"]/2 for k in ("press","push"))
    intervals = {}
    if split=="holdout":
        ids = np.random.default_rng(990).integers(8,size=(10000,8))
        for pair,key in (((135,28),"light"),((155,8),"heavy_as_light")):
            blocks = []
            for seed in SEEDS[split]:
                block = [x for x in cases if x["args"][4]==seed and paired(x,*pair)]
                blocks.append(d.count(block,"visual")[key]-d.count(block,"moment")[key])
            intervals[key] = np.quantile(np.asarray(blocks)[ids].sum(1),[.025,.975]).tolist()
    return dict(cases=cases,groups=groups,passed=ok,separable=ok and candidate,both=both,intervals=intervals)


def collect(task):
    path,args = task
    data = [simulate(x) for x in args]
    path.write_bytes(lzma.compress(json.dumps(data,allow_nan=False).encode(),preset=3))


def smoke(root):
    root.mkdir(parents=True,exist_ok=True)
    probe = json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes()))
    dev = g.hardware(probe,9909000)
    cases = [evaluate(simulate(("dev","box",36,44,9909000,m,"press",n)),dev) for m,n in PAIRS]
    if abs(cases[0]["post"]-cases[1]["post"])>1:
        raise ValueError("unmatched pressure")
    r.write_json(root/"smoke.json",cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("smoke","collect","verify"))
    parser.add_argument("--split",choices=tuple(SEEDS),default="dev")
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--workers",type=int,default=4)
    opt = parser.parse_args()
    root,split = opt.root,opt.split
    if opt.action=="smoke":
        smoke(root)
        return
    if split=="holdout" and not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate")
    out = root/split
    if opt.action=="collect":
        out.mkdir(exist_ok=False,parents=True)
        cohort = jobs(split)
        tasks = [(out/f"{i:03}.xz",cohort[i:i+4]) for i in range(0,len(cohort),4)]
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(collect,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    result = analyze(rows,split,json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes())))
    if opt.action=="verify":
        if result!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        r.write_json(out/"summary.json",result)
    print(split,result["passed"],result["separable"],result["intervals"])


if __name__=="__main__":
    main()
