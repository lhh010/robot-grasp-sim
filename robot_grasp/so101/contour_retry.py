"""Additional orientation after a clean three-frame width rejection."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, count, islice
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import width_boundary as b

d, f, q = b.d, b.f, b.q
v = f.vision


def seeds(start, n):
    return list(islice((k for k in count(start) if .5 <= abs(v.pose(k)[1]) <= 2.4), n))


def jobs(split):
    layers = {"near": seeds(8891000,2)} if split=="dev" else {
        "ordinary": range(8890100,8890108), "near": seeds(8890200,8)}
    return [(layer,s,w,59,k,m) for layer,ks in layers.items() for k in ks
            for s,w in (("box",58),("box",59),("box",60),("cylinder",60)) for m in d.MASSES]


def geometry(image):
    original = v.propose(image)
    result, info = q.contour_plan(image,original)
    if info["reason"] != "area_veto" or q.selected(result)[1] is not None:
        return None
    roi = image[v.ROI:-v.ROI,v.ROI:-v.ROI]
    y,x = np.nonzero(v.CAM[2]-roi>.005)
    points = v.world_xy(x,y,roi[y,x].astype(float))
    pitch = (v.CAM[2]-original["top_m"])/v.FOCAL
    rect = info["rectangle"]
    return dict(xy=points,center=np.array(original["center_m"]),top=original["top_m"],
                yaw=rect["yaw_deg"],fill=float(len(x)*pitch**2/rect["area_m2"]))


def consistent(views):
    if any(x is None or not np.isfinite(x["fill"]) or x["fill"] < .90 for x in views):
        return False
    for a,z in combinations(views,2):
        if np.linalg.norm(a["center"]-z["center"]) > .001:
            return False
        if abs((a["yaw"]-z["yaw"]+45)%90-45) > 1:
            return False
    return True


def decide(frames):
    _, edge = f.a.observe_plan(frames)
    plan, reason = f.fresh(edge,frames[edge["frame"]])
    if reason != "missing_proposal":
        return dict(status="original" if reason=="complete" and plan["frame"]==0 else "other",
                    candidate=None)
    if len(frames)!=3 or any(edge["resets"]) or not all(f.r.valid(x[f.r.ROI]).all() for x in frames):
        return dict(status="unstable",candidate=None)
    views = [geometry(x) for x in frames]
    report = dict(candidate=None,views=[{k:x[k] for k in ("yaw","fill")} if x else None for x in views])
    if not consistent(views):
        return dict(report,status="geometry")
    report["axes"] = []
    for yaw in q.ordered_axes(views[-1]["yaw"]):
        proposals = [v.candidate(x["xy"],x["center"],x["top"],yaw) for x in views]
        report["axes"].append([b.decompose(p) for p in proposals])
        if all(p["width_pass"] for p in proposals):
            return dict(report,status="candidate",candidate=proposals[-1])
    return dict(report,status="width")


def simulate(args):
    _,shape,w,h,seed,mass=args
    item=f.vision.Fixture("stop_0",shape,(w,w,h))
    key="90g_mu1.0"
    model,data=f.live.begin(item,key)
    body=model.geom_bodyid[model.geom("shape").id]
    model.body_inertia[body]*=mass/90
    model.body_mass[body]=mass/1000
    d.mj.mj_setConst(model,data)
    with d.mj.Renderer(model,height=v.PIXELS,width=v.PIXELS) as rr:
        obs,exposures,_=f.live.observe(item,seed,0,"clean",model,data,rr)
    frames,_=f.a.frames_of(obs,exposures,"clean",0)
    proposal=decide(frames)
    row=dict(args=list(args),frames=[f.a.encode(x) for x in frames],decision=proposal,result=None)
    if proposal["candidate"] is None:
        return row
    if not np.array_equal(obs["qpos"],exposures[-1]["qpos"]):
        raise ValueError("stale observation")
    obs.update(candidate=proposal["candidate"],observation=v.propose(frames[-1]),
               depth_sha256=f.a.sha(frames[-1]))
    trial=d.g.Trial("so101",item)
    trial.models=f.s.frozen()
    trial.args=tuple(args[1:])
    trial.scene_args=args
    trial.rule=d.g.RULE
    trial.loss_channel="mixed"
    result=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=("withdraw",))
    for r in result["values"].get(key,[]):
        r["prefixes"] = r["prefixes"][-1:]
    row["result"]=result
    return row

def collect(task):
    path,args=task
    row=simulate(args)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(d.c.canonical(row),preset=3))
    tmp.replace(path)


def verify(path, args):
    row=json.loads(lzma.decompress(path.read_bytes()))
    if tuple(row["args"])!=args:
        raise ValueError("cohort mismatch")
    dec=decide([f.a.decode(x) for x in row["frames"]])
    if d.c.canonical(dec)!=d.c.canonical(row["decision"]):
        raise ValueError("candidate mismatch")
    result=row["result"]
    case=dict(args=args,status=dec["status"],execution=None)
    if (result is None)!=(dec["candidate"] is None):
        raise ValueError("execution gate mismatch")
    if result is None:
        return case
    case["gate"]=result["status"]
    if result["status"]!="admitted":
        if result["values"]:
            raise ValueError("unexpected motion")
        return case
    (r,)=result["values"]["90g_mu1.0"]
    case["execution"]=dict(success=r["success"],collision=r["collision"],released=r["released"],
                           alarm=r["intervention"]["abort"] is not None,peak=r["peak"],stop=r["stop"])
    return case


def report(rows):
    executed=[x["execution"] for x in rows if x["execution"] is not None]
    return dict(n=len(rows),status=Counter(x["status"] for x in rows),
                gates=Counter(x["gate"] for x in rows if "gate" in x),
                executed=len(executed),peak_max=max((x["peak"] for x in executed),default=None),
                **{k:sum(x[k] for x in executed) for k in ("success","collision","released","alarm","stop")})


def summarize(cases):
    groups={}
    for layer in sorted({x["args"][0] for x in cases}):
        rows=[x for x in cases if x["args"][0]==layer]
        seeds=sorted({x["args"][4] for x in rows})
        diff=np.array([report([x for x in rows if x["args"][4]==k])["success"] for k in seeds])
        ix=np.random.default_rng(889).integers(len(seeds),size=(10000,len(seeds)))
        groups[layer]=dict(**report(rows),delta95=np.quantile(diff[ix].sum(1),[.025,.975]).tolist(),
            dimensions={f"{s}_{w}":report([x for x in rows if x["args"][1:3]==(s,w)])
                        for s,w in sorted({x["args"][1:3] for x in rows})})
    return dict(groups=groups,cases=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("dev","holdout"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    tasks=[((a.read or a.out)/f"{i:03}.xz",job) for i,job in enumerate(jobs(a.split))]
    with ProcessPoolExecutor(a.workers) as pool:
        if not a.read:
            list(pool.map(collect,tasks))
        cases=list(pool.map(verify,*zip(*tasks)))
    d.f.live.m.write(a.out/"summary.json",summarize(cases))
