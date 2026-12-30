"""Transfer lift-start boost to first-frame stock admissions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import early_grip as e

d, f = e.d, e.f
SIZES = {"dev": ((39,40),(52,53)), "holdout": ((36,38),(43,44),(49,50),(54,56),(58,59))}
SEEDS = {"dev": range(8921000,8921004), "holdout": range(8920100,8920110)}


def jobs(split):
    return [(split,s,w,h,k,m) for s in d.c.ARMS for w,h in SIZES[split]
            for k in SEEDS[split] for m in d.MASSES]


class Trial(e.Trial):
    def measure_grip(self,obs,paths,mode):
        self.initial_drive = []
        run = super().measure_grip(obs,paths,mode)
        run["drive100"] = self.initial_drive
        return run

    def contact_sample(self,phase):
        sample = super().contact_sample(phase)
        if phase=="lift" and len(self.initial_drive)<50:
            self.initial_drive.append((-self.signs*self.d.qfrc_actuator[self.dofs]).tolist())
        return sample


def simulate(args):
    _,shape,w,h,seed,mass = args
    item = f.vision.Fixture("stop_0",shape,(w,w,h))
    model,data = f.live.begin(item,e.KEY)
    body = model.geom_bodyid[model.geom("shape").id]
    model.body_inertia[body] *= mass/90
    model.body_mass[body] = mass/1000
    d.mj.mj_setConst(model,data)
    with d.mj.Renderer(model,height=f.vision.PIXELS,width=f.vision.PIXELS) as rr:
        obs,exp,_ = f.live.observe(item,seed,0,"clean",model,data,rr)
    frames,_ = f.a.frames_of(obs,exp,"clean",0)
    _,old = f.a.observe_plan(frames)
    plan,reason = f.fresh(old,frames[old["frame"]])
    accepted = reason=="complete" and plan["frame"]==0
    dec = dict(status="candidate" if accepted else "reject",reason=reason,frame=old["frame"],
               candidate=plan["candidate"] if accepted else None)
    row = dict(args=args,decision=dec,frames=[f.a.encode(x) for x in frames],results={})
    if not accepted:
        return row
    obs.update(candidate=dec["candidate"],observation=f.vision.propose(plan["image"]),
               depth_sha256=f.a.sha(plan["image"]))
    for mode in e.MODES:
        arm = Trial("so101",item)
        arm.models = f.s.frozen()
        arm.args = tuple(args[1:])
        arm.scene_args = args
        arm.rule = d.g.RULE
        arm.loss_channel = "mixed"
        row["results"][mode] = f.p.run_arm(arm,obs,physics={e.KEY:(mass/1000,1.)},grips=(mode,))
    return row


def pair(row,args):
    case = e.pair(row,(args,None))
    if "early" not in case:
        return case
    prior = None
    for mode in e.MODES:
        r = row["results"][mode]["values"][e.KEY][0]
        trace = r["telemetry"]["trace"]
        prefix = [x for x in trace if x[0]<=r["intervention"]["planned"]["close"]]
        if prior is not None and prefix!=prior:
            raise ValueError("different pre-lift telemetry")
        prior = prefix
        drive = np.asarray(r["drive100"])
        if drive.shape!=(50,2) or not np.isfinite(drive).all():
            raise ValueError("invalid drive samples")
        case[mode]["initial_Ns"] = float(drive.sum()*.002)
    return case


def report(cases):
    result = e.report(cases)
    pairs = [x for x in cases if "early" in x]
    seeds = sorted({x["args"][4] for x in cases})
    diff = np.array([sum(int(x["early"]["success"])-int(x["stock"]["success"])
                         for x in pairs if x["args"][4]==k) for k in seeds])
    ix = np.random.default_rng(892).integers(len(seeds),size=(10000,len(seeds)))
    result["delta95"] = np.quantile(diff[ix].sum(1),[.025,.975]).tolist()
    result["peak_increases"] = [x["args"] for x in pairs if x["early"]["peak"]>x["stock"]["peak"]]
    for m in e.MODES:
        result[m]["initial_Ns"] = sum(x[m]["initial_Ns"] for x in pairs)
    return result


def collect(task):
    path,args = task
    row = simulate(args)
    pair(row,args)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(d.c.canonical(row),preset=3))
    tmp.replace(path)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SIZES,required=True)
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
    groups={f"{s}_{m}":report([x for x in cases if x["args"][1]==s and x["args"][-1]==m])
            for s in d.c.ARMS for m in d.MASSES}
    d.f.live.m.write(a.out/"summary.json",dict(total=report(cases),groups=groups,cases=cases))
