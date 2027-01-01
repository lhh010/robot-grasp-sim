"""Estimate a mass fraction from two static centers of pressure and RGB-D motion."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import eccentric_load as e

s,g,q,v,r,t = e.s,e.g,e.q,e.v,e.r,e.t
ROOT = Path("experiments/relative_motion")
SEEDS = {"dev":range(9921000,9921003),"holdout":range(9920100,9920108)}
ITEMS = {"dev":(("box",35,45),("cylinder",41,49)),
         "holdout":(("box",34,43),("box",44,53),("cylinder",39,46),("cylinder",47,56))}
MODES = ("moment","unguarded","protected")


def jobs(split):
    return [(split,a,w,h,k,m,scene,n,offset) for k in SEEDS[split] for a,w,h in ITEMS[split]
            for scene in e.SCENES for m,n in q.PAIRS[:2] for offset in e.OFFSETS]


def reposition(m,d,ids,first,direction,start,width,mode):
    d.qpos[:],d.qvel[:] = first
    d.qacc_warmstart[:] = 0
    d.xfrc_applied[:] = 0
    d.qvel[6:] = 0
    if mode=="short":
        d.qpos[7:9] += .003*direction
    else:
        d.qpos[7:9] = start[:2]-(width/2000+.012)*direction
    if mode=="drag":
        d.qvel[:2] = .36*direction
    mj.mj_step(m,d,nstep=800)
    image = q.d.snapshot(m,d)
    contacts = []
    for _ in range(800):
        mj.mj_step(m,d)
        desk,_ = t.sample(m,d,*ids)
        contacts.append(desk)
    return dict(depth=image,contacts=contacts,position=d.qpos[:10].tolist())


def simulate(job):
    args,mass,offset = job[:-2],job[-2],job[-1]
    scene = args[-1]
    m,direction = e.eccentric_bench(args,offset)
    d = mj.MjData(m)
    ids = [m.geom(k).id for k in ("desk","target","other")]
    neighbor = m.body("neighbor").id
    target = m.geom_bodyid[ids[1]]
    m.body_inertia[neighbor] *= 28/20
    m.body_mass[neighbor] = .028
    mj.mj_setConst(m,d)
    mj.mj_resetData(m,d)
    start = d.qpos[:7].copy()
    d.qpos[0] = v.CAM[0]+.21
    mj.mj_step(m,d,nstep=800)
    before = q.d.snapshot(m,d)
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
            after = q.d.snapshot(m,d)
        if i>=800:
            contacts.append(desk)
    actual = e.displacement(m,d,target)
    np.testing.assert_allclose(actual,[offset,0,0],rtol=0,atol=1e-8)
    row = dict(offset=offset,actual=actual.tolist(),args=args,before=before,prior=prior,
               depth=after,contacts=contacts,forces=forces,
               touching=sum(x[0]>0 for x in forces[800:]),neighbor_g=mass)
    first = d.qpos.copy(),d.qvel.copy()
    modes = ["move"]
    if tuple(args[1:4])==ITEMS[args[0]][0] and scene=="press" and args[-2]==155 and offset==4:
        modes += ["short","drag"]
    return dict(row=row,position=first[0][:10].tolist(),
                second={mode:reposition(m,d,ids,first,direction,start,args[2],mode) for mode in modes})


def observe(depth,reference,fits):
    image = s.w.codec.decode(depth)
    h = (v.CAM[2]-image.astype(float))*1000
    center = h[v.PIXELS//2,v.PIXELS//2]
    if not np.isfinite(h).all() or center<=reference+4:
        return None
    centers = []
    for level in (center,reference):
        y,x = np.where(np.abs(h-level)<=2)
        if len(x)<100:
            return None
        pts = 1000*(v.world_xy(x-v.ROI,y-v.ROI,image[y,x].astype(float))-v.CAM[:2])
        centers.append((pts.min(0)+pts.max(0))/2)
    y,x = np.where(h>5)
    footprint = 1000*(v.world_xy(x-v.ROI,y-v.ROI,image[y,x].astype(float))-v.CAM[:2])
    return np.array(centers),t.c.mask_for(footprint,fits) is not None


def solve(masses,delta,cop,inside):
    out = dict(unguarded=None,protected=None,estimate=None,reason="invalid")
    if delta is None or cop is None or not np.isfinite(delta).all() or not np.isfinite(cop).all():
        return out
    target,neighbor = delta
    rel = neighbor-target
    out.update(target_mm=float(np.linalg.norm(target)),relative_mm=float(np.linalg.norm(rel)))
    if out["target_mm"]>2:
        return dict(out,reason="drag")
    if out["relative_mm"]<40:
        return dict(out,reason="short")
    if any(x is None or not np.isfinite(x) or x<=0 for x in masses) or abs(masses[0]-masses[1])>5:
        return dict(out,reason="mass")
    ratio = float((cop-target)@rel/(rel@rel))
    if not 0<=ratio<=1 or np.linalg.norm(cop-target-ratio*rel)>2:
        return dict(out,reason="residual")
    estimate = float(np.mean(masses)*(1-ratio))
    light = estimate+4<145
    return dict(out,estimate=estimate,unguarded=light,protected=light if inside else None,
                reason="valid" if inside else "boundary")


def evaluate(data,device):
    row = data["row"]
    base = q.evaluate(row,device)
    args = row["args"]
    initial = (v.CAM[2]-s.w.codec.decode(row["before"]).astype(float))*1000
    ref = np.quantile(initial[initial>5],.9)
    first = observe(row["depth"],ref,device["results"]["calibrated"])
    record = dict(args=args,offset=row["offset"],ever=base["ever"],moment=base["moment"],faults={})
    for mode,z in data["second"].items():
        second = observe(z["depth"],ref,device["results"]["calibrated"])
        # A fresh pressure-channel RNG key retains the same device and calibration.
        keys = [*args[:5],None,None]
        keys[3] += 2000
        raw = [[p[:3] for p in step] for step in z["contacts"]]
        scale = s.w.integrate(s.w.pack(raw),[*device["origin"],device["angle"]],104)
        obs = r.table_scale.decide(*r.table_scale.sample(dict(args=keys,scale=scale),"stress"),800)
        m2 = obs["estimate"] if obs["light"] is not None else None
        _,center,loss = q.center_measurements(z["contacts"],device,args[4]+1000000)
        cop = None if center is None or base["moment_center"] is None else center-base["moment_center"]
        visible = first is not None and second is not None
        result = solve([base["post"],m2],second[0]-first[0] if visible else None,cop,
                       visible and first[1] and second[1])
        result["lost"] = max(loss or 0,base["excluded"] or 0)
        result["actual_mm"] = float(1000*np.linalg.norm(np.subtract(z["position"][7:9],data["position"][7:9])))
        if mode=="move":
            record.update(result)
        else:
            record["faults"][mode] = result
    return record

def summarize(group):
    stats = {m:q.d.count(group,m) for m in MODES}
    for m in MODES:
        stats[m]["leaked"] = sum(x["lost"]>5 and x[m] is True for x in group)
    stats["reasons"] = {k:sum(x["reason"]==k for x in group) for k in sorted({x["reason"] for x in group})}
    return dict(n=len(group),**stats)


def analyze(rows,split,probe):
    if [(*x["row"]["args"],x["row"]["neighbor_g"],x["row"]["offset"]) for x in rows]!=jobs(split):
        raise ValueError("cohort drift")
    devices = {k:g.hardware(probe,k) for k in SEEDS[split]}
    cases = [evaluate(x,devices[x["row"]["args"][4]]) for x in rows]
    groups = {str(i):summarize([x for x in cases if x["offset"]==i]) for i in e.OFFSETS}
    z = {"all":summarize(cases),**groups}
    for scene in e.SCENES:
        z[scene] = summarize([x for x in cases if x["args"][-1]==scene])
    faults = [x["faults"] for x in cases if x["faults"]]
    detected = len(faults)==len(devices) and all(
        f[m]["reason"]==m and f[m]["protected"] is None for f in faults for m in ("drag","short"))
    ok = (detected and all(g.valid_device(d) for d in devices.values())
          and not any(x["ever"] for x in cases if x["args"][-1]=="gap")
          and sum(x["ever"] for x in cases if x["args"][-1]=="press")>=len(cases)/4
          and z["4"]["moment"]["heavy_as_light"]>0)
    accepted = all(not t["protected"]["heavy_as_light"] and not t["protected"]["leaked"]
                   and t["protected"]["light"]>=t["n"]/4 for t in groups.values())
    interval = None
    if split=="holdout":
        delta = []
        for k in SEEDS[split]:
            block = [x for x in cases if x["offset"]==4 and x["args"][4]==k]
            delta.append(q.d.count(block,"moment")["heavy_as_light"]-q.d.count(block,"protected")["heavy_as_light"])
        draws = np.random.default_rng(992).integers(8,size=(10000,8))
        interval = np.quantile(np.array(delta)[draws].sum(1),[.025,.975]).tolist()
    return dict(cases=cases,groups=z,passed=ok,separable=ok and accepted,interval=interval,detected=detected)


def collect(task):
    path,args = task
    data = [simulate(x) for x in args]
    path.write_bytes(lzma.compress(json.dumps(data,allow_nan=False).encode(),preset=3))


def smoke(root):
    root.mkdir(parents=True,exist_ok=True)
    job = ("dev","box",35,45,9929000,155,"press",8,4)
    trial = simulate(job)
    if trial["row"]!=e.simulate(job):
        raise ValueError("paired execution drift")
    probe = json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes()))
    r.write_json(root/"smoke.json",dict(parity=True,result=evaluate(trial,g.hardware(probe,job[4]))))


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
        tasks = [(out/f"{i:03}.xz",cohort[i:i+3]) for i in range(0,len(cohort),3)]
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(collect,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    result = analyze(rows,split,json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes())))
    if opt.action=="verify":
        if result!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        r.write_json(out/"summary.json",result)
    print(split,result["passed"],result["separable"],result["interval"])


if __name__=="__main__":
    main()
