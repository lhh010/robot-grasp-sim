"""Paired placement duration controls, with matched pre-descent state."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import placement_descent as p

t = p.t
MODES = (*p.MODES, "dwell", "tail")
EXTRA = dict(early=0, stock=0, early_slow=575, dwell=575, tail=288)
SIZES = {"dev": ((38,40),(50,52)), "holdout": ((36,38),(40,42),(48,50),(56,58))}
SEEDS = {"dev": range(9071000,9071002), "holdout": range(9070100,9070106)}
METRICS = ("strict","success","collision","high","released","alarm","stop")
CONTRASTS = (("early_slow","dwell"),("tail","early_slow"),("early_slow","early"),
             ("early_slow","stock"),("tail","stock"))


def jobs(split):
    return [(split,s,w,h,k,m) for s in t.d.c.ARMS for w,h in SIZES[split]
            for k in SEEDS[split] for m in t.d.MASSES]


def shards(root):
    return [x for path in sorted(root.glob("[0-9][0-9][0-9].xz"))
            for x in json.loads(lzma.decompress(path.read_bytes()))]


def run_of(row,mode):
    return row["results"][mode]["values"][t.e.KEY][0]


def history():
    rows = shards(p.ROOT/"holdout")
    cases = []
    for x,args in zip(rows,p.jobs("holdout"),strict=True):
        r = p.case(x,args)
        if "early_slow" not in r:
            raise ValueError("expected admitted history")
        run = run_of(x,"early_slow")
        info = run["intervention"]
        plan = info["planned"]
        collision = run["telemetry"]["events"].get("jaw_collision")
        cap = min(plan["place"]+1,(info["abort"] or {}).get("step",10**6),
                  (collision or {}).get("step",10**6))
        trace = run["telemetry"]["trace"]
        packets,ref,kind,_ = p.delivered(trace,t.d.n.v.channel(args),plan,cap)
        hits = p.events(packets,ref)
        cases.append(dict(args=args,strict=r["early_slow"]["strict"],reference=kind,
                          collision=collision,cap=cap,events=hits,
                          lead_ms={k:2*(cap-v) if v is not None else None for k,v in hits.items()}))
    return dict(cases=cases,counts={g:{k:sum(x["events"][k] is not None for x in cases
                            if x["strict"]==ok) for k in p.FEATURES}
                            for g,ok in (("strict",True),("other",False))})


def retime(path,mode):
    if len(path)!=576:
        raise ValueError("unexpected place length")
    if mode=="dwell":
        return np.concatenate((path,np.repeat(path[-1:],575,axis=0)))
    if mode=="tail":
        return np.concatenate((path[:287],p.slow_path(path[287:])))
    raise ValueError("unknown duration control")


class Trial(p.Trial):
    def measure_grip(self,obs,paths,mode):
        if mode in ("dwell","tail"):
            paths = [(ph,retime(path,mode) if ph=="place" else path) for ph,path in paths]
            mode = "early"
        return super().measure_grip(obs,paths,mode)


def simulate(args,trial_type=Trial,modes=MODES):
    _,shape,w,h,seed,mass = args
    item = t.f.vision.Fixture("stop_0",shape,(w,w,h))
    model,data = t.f.live.begin(item,t.e.KEY)
    body = model.geom_bodyid[model.geom("shape").id]
    model.body_inertia[body] *= mass/90
    model.body_mass[body] = mass/1000
    t.d.mj.mj_setConst(model,data)
    with t.d.mj.Renderer(model,height=t.f.vision.PIXELS,width=t.f.vision.PIXELS) as rr:
        obs,exp,_ = t.f.live.observe(item,seed,0,"clean",model,data,rr)
    frames,_ = t.f.a.frames_of(obs,exp,"clean",0)
    _,old = t.f.a.observe_plan(frames)
    plan,reason = t.f.fresh(old,frames[old["frame"]])
    accepted = reason=="complete" and plan["frame"]==0
    dec = dict(status="candidate" if accepted else "reject",reason=reason,frame=old["frame"],
               candidate=plan["candidate"] if accepted else None)
    row = dict(args=args,decision=dec,frames=[t.f.a.encode(x) for x in frames],results={})
    if not accepted:
        return row
    obs.update(candidate=dec["candidate"],observation=t.f.vision.propose(plan["image"]),
               depth_sha256=t.f.a.sha(plan["image"]))
    for mode in modes:
        arm = trial_type("so101",item)
        arm.models = t.f.s.frozen()
        arm.args = tuple(args[1:])
        arm.scene_args = args
        arm.rule = t.d.g.RULE
        arm.loss_channel = "mixed"
        row["results"][mode] = t.f.p.run_arm(arm,obs,physics={t.e.KEY:(mass/1000,1.)},grips=(mode,))
    return row


def check_prefix(a,b,extra):
    pa,pb = (r["intervention"]["planned"] for r in (a,b))
    if any(pb[k]-v!=(extra if k in ("place","release","retreat") else 0) for k,v in pa.items()):
        raise ValueError("incorrect duration")
    if any(a[k]!=b[k] for k in ("pre_place_prefix","before","stop")):
        raise ValueError("pre-place state changed")
    def prefix(r):
        return [x for x in r["telemetry"]["trace"] if x[0]<=pa["carry"]]
    if prefix(a)!=prefix(b) or b["steps"]-a["steps"]!=(0 if a["stop"] else extra):
        raise ValueError("prefix or horizon changed")


def outcome(r):
    return dict(success=r["success"],strict=p.bounds.strict(r),collision=r["collision"],
                high=p.bounds.high(r),peak=r["peak"],released=r["released"],steps=r["steps"],
                alarm=r["intervention"]["abort"] is not None,stop=r["stop"],
                stage="success" if r["success"] else p.stage(r))


def case(row,args):
    x = p.case(row,args)
    if "early_slow" in x:
        for m in ("dwell","tail"):
            r = run_of(row,m)
            check_prefix(run_of(row,"early"),r,EXTRA[m])
            x[m] = outcome(r)
    return x


def report(cases,modes,contrasts,rng_seed):
    paired = [x for x in cases if modes[-1] in x]
    seeds = sorted({x["args"][4] for x in cases})
    ix = np.random.default_rng(rng_seed).integers(len(seeds),size=(10000,len(seeds)))
    totals = {}
    for m in modes:
        runs = [x[m] for x in paired]
        totals[m] = dict(**{k:sum(r[k] for r in runs) for k in METRICS},
                         peak=max((r["peak"] for r in runs),default=None),
                         seconds=sum(r["steps"] for r in runs)*.002,
                         stages=Counter(r["stage"] for r in runs))
    changes = {}
    for new,old in contrasts:
        records = changes[new+"_vs_"+old] = {}
        for k in METRICS:
            added = [x["args"] for x in paired if x[new][k] and not x[old][k]]
            lost = [x["args"] for x in paired if x[old][k] and not x[new][k]]
            delta = Counter(z[4] for z in added)
            delta.subtract(z[4] for z in lost)
            block = np.array([delta[s] for s in seeds])
            records[k] = dict(added=added,removed=lost,
                              interval=np.quantile(block[ix].sum(1),[.025,.975]).tolist())
    return dict(n=len(cases),paired=len(paired),actual=len(paired)*len(modes),
                totals=totals,changes=changes)


def summarize(rows,expected,scorer=case,modes=MODES,contrasts=CONTRASTS,rng_seed=907):
    cases = [scorer(x,a) for x,a in zip(rows,expected,strict=True)]
    def stats(subset):
        return report(subset,modes,contrasts,rng_seed)
    groups = {f"{s}_{m}":stats([x for x in cases if x["args"][1]==s and x["args"][-1]==m])
              for s,m in sorted({(x["args"][1],x["args"][-1]) for x in cases})}
    return dict(total=stats(cases),groups=groups,cases=cases)


def collect(task):
    path,args = task
    rows = [simulate(a) for a in args]
    for x,a in zip(rows,args):
        case(x,a)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(t.d.c.canonical(rows),preset=3))
    tmp.replace(path)


def main(worker=collect,schedule=jobs,analyze=summarize,historical=history):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("dev","holdout","history"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    opt = parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    if opt.split=="history":
        result = historical()
    else:
        expected = schedule(opt.split)
        if not opt.read:
            tasks = [(opt.out/f"{i:03}.xz",expected[i:i+2]) for i in range(0,len(expected),2)]
            with ProcessPoolExecutor(opt.workers) as pool:
                list(pool.map(worker,tasks))
        result = analyze(shards(opt.read or opt.out),expected)
    t.f.live.m.write(opt.out/"summary.json",result)


if __name__=="__main__":
    main()
