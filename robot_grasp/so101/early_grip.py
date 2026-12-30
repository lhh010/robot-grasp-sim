"""Pair stock and lift-start grip on previously rejected contour candidates."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import contour_retry as c

d, f = c.d, c.f
KEY = "90g_mu1.0"
MODES = ("stock","early")


def jobs(split):
    if split=="holdout":
        return [(("near","box",w,59,k,m),None) for k in c.seeds(8910100,12)
                for w in (58,59) for m in d.MASSES]
    jobs = []
    for cohort in ("dev","holdout"):
        root=Path("experiments/contour_retry")/cohort
        for i,x in enumerate(json.loads((root/"summary.json").read_bytes())["cases"]):
            if x["execution"] is not None:
                jobs.append((tuple(x["args"]),root/f"{i:03}.xz"))
    return jobs


class Trial(d.g.Trial):
    def contact_sample(self,phase):
        result = super().contact_sample(phase)
        if phase=="close" and self.steps==self.planned["close"]:
            self.before = f.p.pick.support.state_digest(self.d.qpos,self.d.qvel,self.d.ctrl)
            if self.early_grip:
                self.switch = 0
                self.nominal = .85
        return result

    def measure_grip(self,obs,paths,mode):
        self.early_grip = mode=="early"
        self.before = None
        r = super().measure_grip(obs,paths,"withdraw")
        if not self.before or (self.early_grip and r["switch"]!=0):
            raise ValueError("missing lift boundary")
        r.update(before=self.before,high_steps=self.high_steps,drive_Ns=self.drive_integral,
                 normal_Ns=self.normal_integral)
        r["prefixes"]=r["prefixes"][-1:]
        return r


def simulate(job):
    args, previous=job
    _,shape,w,h,seed,mass=args
    item=f.vision.Fixture("stop_0",shape,(w,w,h))
    model,data=f.live.begin(item,KEY)
    body=model.geom_bodyid[model.geom("shape").id]
    model.body_inertia[body]*=mass/90
    model.body_mass[body]=mass/1000
    d.mj.mj_setConst(model,data)
    with d.mj.Renderer(model,height=c.v.PIXELS,width=c.v.PIXELS) as rr:
        obs,exp,_=f.live.observe(item,seed,0,"clean",model,data,rr)
    frames,_=f.a.frames_of(obs,exp,"clean",0)
    dec=c.decide(frames)
    row=dict(args=args,frames=[f.a.encode(x) for x in frames],decision=dec,results={})
    if dec["candidate"] is None:
        if previous:
            raise ValueError("lost historical candidate")
        return row
    if not np.array_equal(obs["qpos"],exp[-1]["qpos"]):
        raise ValueError("stale observation")
    obs.update(candidate=dec["candidate"],observation=c.v.propose(frames[-1]),
               depth_sha256=f.a.sha(frames[-1]))
    for mode in MODES:
        arm=Trial("so101",item)
        arm.models=f.s.frozen()
        arm.args=tuple(args[1:])
        arm.scene_args=args
        arm.rule=d.g.RULE
        arm.loss_channel="mixed"
        row["results"][mode]=f.p.run_arm(arm,obs,physics={KEY:(mass/1000,1.)},grips=(mode,))
    return row


def pair(row, job):
    args,previous=job
    if tuple(row["args"])!=args:
        raise ValueError("wrong assignment")
    decision=row["decision"]
    case=dict(args=args,status=decision["status"])
    results=row["results"]
    if decision["candidate"] is None:
        if results or previous:
            raise ValueError("unexpected candidate")
        return case
    stock,early=(results[m] for m in MODES)
    if stock["status"]!=early["status"] or stock.get("path_hash")!=early.get("path_hash"):
        raise ValueError("different paths")
    case["gate"]=stock["status"]
    if stock["status"]!="admitted":
        if previous:
            raise ValueError("lost historical admission")
        return case
    runs=[x["values"][KEY][0] for x in (stock,early)]
    if runs[0]["before"]!=runs[1]["before"]:
        raise ValueError("unpaired closure")
    if previous:
        old=json.loads(lzma.decompress(previous.read_bytes()))
        if old["result"]["values"][KEY][0]["trajectory"]!=runs[0]["trajectory"]:
            raise ValueError("historical stock trajectory mismatch")
    for mode,r in zip(MODES,runs):
        case[mode]={k:r[k] for k in ("success","collision","peak","released","high_steps","normal_Ns","drive_Ns","switch")}
        case[mode]["alarm"]=r["intervention"]["abort"] is not None
    return case


def report(cases):
    pairs=[x for x in cases if "early" in x]
    result=dict(n=len(cases),paired=len(pairs),status=Counter(x["status"] for x in cases))
    seeds=sorted({x["args"][4] for x in cases})
    def diff(x):
        return int(x["early"]["success"])-int(x["stock"]["success"])
    weights=np.array([sum(diff(x) for x in pairs if x["args"][4]==k) for k in seeds])
    ix=np.random.default_rng(891).integers(len(seeds),size=(10000,len(seeds)))
    result.update(saved=sum(diff(x)>0 for x in pairs),lost=sum(diff(x)<0 for x in pairs),
                  delta95=np.quantile(weights[ix].sum(1),[.025,.975]).tolist())
    for mode in MODES:
        rows=[x[mode] for x in pairs]
        result[mode]=dict(peak_max=max((x["peak"] for x in rows),default=None),
                          **{k:sum(x[k] for x in rows) for k in
                             ("success","alarm","collision","released","high_steps","drive_Ns","normal_Ns")})
    return result


def collect(task):
    path,job=task
    row=simulate(job)
    pair(row,job)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(d.c.canonical(row),preset=3))
    tmp.replace(path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("dev","holdout"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    tasks=[((a.read or a.out)/f"{i:03}.xz",job) for i,job in enumerate(jobs(a.split))]
    if not a.read:
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(collect,tasks))
    cases=[pair(json.loads(lzma.decompress(path.read_bytes())),job) for path,job in tasks]
    result=dict(cases=cases,total=report(cases),mass={str(m):report([x for x in cases if x["args"][-1]==m])
                                                     for m in d.MASSES})
    d.f.live.m.write(a.out/"summary.json",result)
