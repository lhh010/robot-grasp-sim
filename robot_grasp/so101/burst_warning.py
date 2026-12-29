"""Replay placement warnings under fixed burst losses, without changing physics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import bounded_gap as b

d = b.d
SIZES = {"dev":((40,39),(50,51)), "holdout":((37,36),(44,43),(49,48),(55,54),(58,57))}
SEEDS = {"dev":range(8471000,8471004),"holdout":range(8470100,8470112)}
BURSTS = (320,240,160)
MODES = ("adjacent","gap1","bilateral")


def jobs(split):
    return [(split,s,w,h,k,(135,145)[(i+j)%2]) for s in d.c.ARMS
            for i,(w,h) in enumerate(SIZES[split]) for j,k in enumerate(SEEDS[split])]


def mask(trace,keep,deadline,ms):
    result = keep.copy()
    if ms:
        j = next(i for i,x in enumerate(trace) if x[0]>=deadline+1-ms//2)
        result[j:j+5] = False
    return result


def bilateral(trace,keep,noise,end):
    for j,x in enumerate(trace):
        if x[0]+d.DELAY>end:
            break
        if keep[j] and x[1]=="place" and min(np.asarray(x[2:4])+noise[j])>2.:
            return x[0]+d.DELAY+1
    return None


def evaluate(row):
    ref = b.score(row)
    group = ref["group"]
    report = dict(args=row["args"],group=group,actual=ref["actual"])
    if group in ("reject","early"):
        return report
    r = row["runs"][0]
    keep,noise,_ = d.n.v.channel(row["args"])
    trace = r["telemetry"]["trace"]
    info = r["intervention"]
    deadline = info["planned"]["place"]
    end = min(deadline,info["abort"]["step"]-1) if info["abort"] else deadline
    for ms in (0,*BURSTS):
        received = mask(trace,keep,deadline,ms)
        hits = [b.detect(trace,received,noise,end,i) for i in (0,1)]
        times = [(hit or {}).get("usable") for hit in hits]
        if not ms:
            for hit,key in zip(hits,MODES[:2]):
                scored = dict(hit,lead_ms=2*(deadline+1-hit["usable"])) if hit else None
                if scored!=ref[key]:
                    raise ValueError("unmodified channel changed")
        single = bilateral(trace,received,noise,end)
        times.append(min((x for x in (single,times[1]) if x is not None),default=None))
        report[str(ms)] = {key:2*(deadline+1-t) if t is not None else None
                           for key,t in zip(MODES,times)}
    return report


def adverse(case,mode,windows):
    times = [case[str(t)][mode] for t in windows]
    if case["group"]=="failed":
        return any(t is None or t<60 for t in times)
    return any(t is not None for t in times)


def summarize(root,split):
    records = []
    for i,args in enumerate(jobs(split)):
        row = json.loads(lzma.decompress((root/f"{i:03}.xz").read_bytes()))
        if tuple(row["args"])!=args:
            raise ValueError("unexpected assignment")
        records.append(evaluate(row))
    groups = {}
    seeds = SEEDS[split]
    ix = np.random.default_rng(847).integers(len(seeds),size=(10000,len(seeds)))
    for group in ("failed","released","alarm","early","reject"):
        subset = [x for x in records if x["group"]==group]
        stats = dict(n=len(subset))
        if group not in ("early","reject"):
            for name in MODES:
                def bad(x):
                    return int(adverse(x,name,BURSTS))
                diff = np.array([sum(bad(x)-int(adverse(x,"gap1",BURSTS))
                                     for x in subset if x["args"][4]==k) for k in seeds])
                stats[name] = dict(clean=sum(adverse(x,name,[0]) for x in subset),
                    stressed=sum(map(bad,subset)),interval=np.quantile(diff[ix].sum(1),[.025,.975]).tolist(),
                    missed=sum(any(x[str(ms)][name] is None for ms in BURSTS) for x in subset)
                    if group=="failed" else None)
        groups[group] = stats
    return dict(groups=groups,cases=records,actual=sum(x["actual"] for x in records))


def collect(job):
    path,args = job
    row = d.simulate(args)
    evaluate(row)
    path.write_bytes(lzma.compress(d.c.canonical(row),preset=3))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SIZES,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.read:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(collect,[(args.out/f"{i:03}.xz",x) for i,x in enumerate(jobs(args.split))]))
    d.f.live.m.write(args.out/"summary.json",summarize(args.read or args.out,args.split))
