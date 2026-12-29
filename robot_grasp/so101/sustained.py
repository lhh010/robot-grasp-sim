"""Fresh no-action validation of sustained tactile warnings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import normal_release_motion as n
from robot_grasp.so101 import preload_touch as touch

SIZES = {"dev":((38,37),),"holdout":((35,34),(40,41),(47,46),(53,52),(57,56))}
SEEDS = {"dev":range(8371000,8371004),"holdout":range(8370100,8370112)}


def jobs(split):
    return [(split,s,w,h,k,(135,145)[(i+j)%2]) for s in n.c.ARMS
            for i,(w,h) in enumerate(SIZES[split]) for j,k in enumerate(SEEDS[split])]


def collect(task):
    args,path = task
    row = n.simulate(args)
    n.verify(row)
    path.write_bytes(lzma.compress(n.c.canonical(row),preset=3))


def detect(trace,keep,noise,end,length):
    count = 0
    for j,x in enumerate(trace):
        if x[0]+20>end:
            break
        high = x[1]=="place" and keep[j] and max(np.asarray(x[2:4])+noise[j])>2
        count = count+1 if high else 0
        if count==length:
            return x[0]+21
    return None


def score(row):
    n.verify(row)
    if not row["runs"]:
        return dict(group="reject")
    r = row["runs"][0]
    if r["stop"]:
        return dict(group="early")
    keep,noise,_ = n.v.channel(row["args"])
    trace = r["telemetry"]["trace"]
    if [x[0] for x in trace]!=list(range(1,r["steps"]+1,10)):
        raise ValueError("missing source index")
    alarm = r["intervention"]["abort"]
    deadline = r["intervention"]["planned"]["place"]
    end = min(deadline,alarm["step"]-1) if alarm else deadline
    first = touch.first_high(trace,keep,noise,end)
    if detect(trace,keep,noise,end,2)!=(first or {}).get("usable"):
        raise ValueError("baseline drift")
    group = "alarm" if alarm else "released" if r["released"] else "failed"
    out = dict(group=group)
    for length in (2,3):
        usable = detect(trace,keep,noise,end,length)
        out[str(length)] = None if usable is None else 2*(deadline+1-usable)
    return out


def summarize(folder,split):
    cases = []
    for i,args in enumerate(jobs(split)):
        row = json.loads(lzma.decompress((folder/f"{i:03}.xz").read_bytes()))
        if tuple(row["args"])!=args:
            raise ValueError("changed assignment")
        cases.append(dict(args=list(args),actual=len(row["runs"]),**score(row)))
    groups = {}
    ix = np.random.default_rng(837).integers(len(SEEDS[split]),size=(10000,len(SEEDS[split])))
    for group in ("failed","released","alarm","reject","early"):
        rows = [x for x in cases if x["group"]==group]
        stats = dict(n=len(rows))
        for mode in ("2","3"):
            ms = [x[mode] for x in rows if x.get(mode) is not None]
            stats[mode] = dict(hits=len(ms),short=sum(t<60 for t in ms),min_ms=min(ms,default=None))
        lost = np.array([sum(x.get("2") is not None and x.get("3") is None
                         for x in rows if x["args"][4]==s) for s in SEEDS[split]])
        stats["removed"] = int(lost.sum())
        stats["interval"] = np.quantile(lost[ix].sum(1),[.025,.975]).tolist()
        groups[group] = stats
    return dict(groups=groups,cases=cases,actual=sum(x["actual"] for x in cases))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=SEEDS,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if not args.read:
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(collect,[(a,args.out/f"{i:03}.xz") for i,a in enumerate(jobs(args.split))]))
    n.f.live.m.write(args.out/"summary.json",summarize(args.read or args.out,args.split))
