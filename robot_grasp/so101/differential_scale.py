"""Sequential bench weighing with a visible neighbor-presence witness."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import contact_transfer as t

s,g,v,r = t.s,t.g,t.v,t.r
ROOT = Path("experiments/differential_scale")
SEEDS = {"dev":range(9891000,9891004),"holdout":range(9890100,9890112)}
ITEMS = {"dev":(("box",33,43),("box",47,54),("cylinder",41,49)),
         "holdout":(("box",35,45),("box",44,52),("box",49,58),
                    ("cylinder",40,48),("cylinder",47,55))}
SCENES = ("gap","press","push","removed")
MODES = ("whole","contour","difference","visual")


def jobs(split):
    return [(split,a,w,h,k,m,f) for k in SEEDS[split] for a,w,h in ITEMS[split]
            for m in (135,155) for f in SCENES]


def snapshot(model,d):
    with mj.Renderer(model,height=v.PIXELS,width=v.PIXELS) as renderer:
        renderer.enable_depth_rendering()
        renderer.update_scene(d,camera="overhead")
        return s.w.codec.encode(renderer.render().astype("<f4"))


def simulate(args):
    scene = args[-1]
    m,direction = t.bench((*args[:-1],"gap" if scene=="removed" else scene))
    d = mj.MjData(m)
    ids = [m.geom(k).id for k in ("desk","target","other")]
    neighbor = m.body("neighbor").id
    k = args[4]
    mass = float(np.random.default_rng([989,k,args[2]]).choice([12,20,28]))
    m.body_inertia[neighbor] *= mass/20
    m.body_mass[neighbor] = mass/1000
    mj.mj_setConst(m,d)
    mj.mj_resetData(m,d)
    start = d.qpos[:7].copy()
    d.qpos[0] = v.CAM[0]+.21
    mj.mj_step(m,d,nstep=800)
    before = snapshot(m,d)
    prior = []
    for _ in range(800):
        mj.mj_step(m,d)
        desk,_ = t.sample(m,d,*ids)
        prior.append([p[:3] for p in desk])
    d.qpos[:7] = start
    d.qvel[:6] = 0
    if scene=="removed":
        d.qpos[7] = v.CAM[0]+.21
        d.qvel[6:] = 0
    d.qacc_warmstart[:] = 0
    contacts,forces = [],[]
    for i in range(1600):
        d.xfrc_applied[neighbor,:2] = -direction*t.drive(scene,i)
        mj.mj_step(m,d)
        desk,pair = t.sample(m,d,*ids)
        forces.append(pair)
        if i==799:
            after = snapshot(m,d)
        if i>=800:
            contacts.append(desk)
    return dict(args=args,before=before,prior=prior,depth=after,contacts=contacts,forces=forces,
                touching=sum(x[0]>0 for x in forces[800:]),neighbor_g=mass)


def witness(before,after):
    empty = dict(valid=False,ratio=None,distance=None)
    if any(x.shape!=(v.PIXELS,v.PIXELS) or not np.isfinite(x).all() or x.min()<=0 for x in (before,after)):
        return empty
    h = 1000*(v.CAM[2]-before.astype(float))
    if (h>5).sum()<100:
        return empty
    top = np.quantile(h[h>5],.9)
    plateaus = []
    for x in (before,after):
        y,u = np.where(np.abs(1000*(v.CAM[2]-x.astype(float))-top)<=2)
        if len(y)<100:
            return empty
        plateaus.append(v.world_xy(u-v.ROI,y-v.ROI,x[y,u].astype(float)))
    ratio = len(plateaus[1])/len(plateaus[0])
    dist = float(1000*np.linalg.norm(plateaus[0].mean(0)-plateaus[1].mean(0)))
    return dict(valid=.6<=ratio<=1.4 and dist<=12,ratio=ratio,distance=dist)


def difference(pre,post):
    if pre is None or post is None or not np.isfinite([pre,post]).all():
        return None
    return bool(post-pre+4<145)


def measure(row,device):
    pose = [*device["origin"],device["angle"]]
    scale = s.w.integrate(s.w.pack(row["prior"]),pose,104)
    after = s.w.integrate(s.w.pack([[p[:3] for p in step] for step in row["contacts"]]),pose,104)
    args = [*row["args"][:5],None,None]
    def reading(x,prior):
        # Height is only a channel RNG key, not an estimator input. Disjoint
        # prior substream; both passes retain the same device seed.
        keys = args.copy()
        keys[3] += 1000*int(prior)
        packets,cal = r.table_scale.sample(dict(args=keys,scale=x),"stress")
        z = r.table_scale.decide(packets,cal,800)
        return z["estimate"] if z["light"] is not None else None
    return reading(scale,True),reading(after,False)


def evaluate(row,device):
    if len(row["prior"])!=800:
        raise ValueError("incomplete prior")
    z = t.evaluate(row,device)
    check = witness(s.w.codec.decode(row["before"]),s.w.codec.decode(row["depth"]))
    pre,post = measure(row,device)
    light = difference(pre,post)
    return dict(args=row["args"],ever=z["ever"],active=z["steps"]>0,neighbor_g=row["neighbor_g"],
                check=check,pre=pre,post=post,whole=z["whole"]["light"],contour=z["contour"]["light"],
                difference=light,visual=light if check["valid"] and z["contour"]["cells"] else None)

def count(rows,m):
    return r.table_scale.counts([(x["args"][-2],x[m]) for x in rows])


def summarize(rows):
    return dict(n=len(rows),light_n=sum(x["args"][-2]==135 for x in rows),
                ever=sum(x["ever"] for x in rows),active=sum(x["active"] for x in rows),
                witnessed=sum(x["check"]["valid"] for x in rows),
                **{m:count(rows,m) for m in MODES})


def gates(z):
    good = (not z["gap"]["ever"] and not z["removed"]["ever"]
            and all(z[k]["ever"]>=z[k]["n"]/2 for k in ("press","push"))
            and z["removed"]["difference"]["heavy_as_light"]>0)
    active = z["active"]
    accepted = (good and z["all"]["visual"]["heavy_as_light"]==0
                and z["removed"]["visual"]["missing"]==z["removed"]["n"]
                and active["visual"]["light"]>=active["light_n"]/2
                and active["visual"]["light"]>active["contour"]["light"])
    return good,accepted


def analyze(rows,split,probe):
    if [tuple(x["args"]) for x in rows]!=jobs(split):
        raise ValueError("wrong cohort")
    devices = {k:g.hardware(probe,k) for k in SEEDS[split]}
    if not all(g.valid_device(d) for d in devices.values()):
        raise ValueError("invalid grid")
    cases = [evaluate(x,devices[x["args"][4]]) for x in rows]
    totals = {m:summarize([x for x in cases if x["args"][-1]==m]) for m in SCENES}
    totals.update(all=summarize(cases),active=summarize([x for x in cases if x["active"]]),
                  inactive=summarize([x for x in cases if not x["active"]]))
    good,accepted = gates(totals)
    interval = None
    if split=="holdout":
        delta = []
        for k in SEEDS[split]:
            group = [x for x in cases if x["args"][4]==k and x["args"][-1] in ("push","press")]
            delta.append(count(group,"visual")["light"]-count(group,"contour")["light"])
        draws = np.random.default_rng(989).integers(12,size=(10000,12))
        interval = np.quantile(np.asarray(delta)[draws].sum(1),[.025,.975]).tolist()
    return dict(cases=cases,totals=totals,passed=good,separable=accepted,interval=interval)


def collect(task):
    path,args = task
    data = [simulate(x) for x in args]
    path.write_bytes(lzma.compress(json.dumps(data,allow_nan=False).encode(),preset=3))


def smoke(root):
    root.mkdir(parents=True,exist_ok=True)
    probe = json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes()))
    d = g.hardware(probe,9899000)
    cases = [evaluate(simulate(("dev","box",33,43,9899000,155,scene)),d) for scene in SCENES]
    if cases[0]["ever"] or cases[-1]["visual"] is not None:
        raise ValueError("smoke parity")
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
    print(split,result["passed"],result["separable"],result["interval"])


if __name__=="__main__":
    main()
