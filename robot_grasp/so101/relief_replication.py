"""Independent pose/channel replication with five fixed critical-load fixtures."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path
from unittest.mock import patch

import numpy as np

from robot_grasp.so101 import relief_timing as t

amp = t.amp
ITEMS = (("box",35,32,135),("box",55,57,145),("box",49,50,145),
         ("cylinder",56,58,145),("cylinder",45,47,145))
SEEDS = {"dev":range(6341000,6341002),"holdout":range(6340100,6340112)}


def jobs(split):
    return [(split,s,w,h,k,m) for s,w,h,m in ITEMS for k in SEEDS[split]]


def collect(job):
    args,out = job
    with patch.object(amp,"Trial",t.Observer):
        row = amp.simulate(args)
    amp.verify(row)
    out.write_bytes(lzma.compress(amp.c.canonical(row),preset=3))


def check(row,args):
    if tuple(row["args"])!=args:
        raise ValueError("wrong scene")
    amp.verify(row)
    flags = Counter(n=1)
    events = {}
    if not row["runs"]:
        flags["reject"] = 1
        return flags,events
    a = row["runs"][0]
    flags["trigger"] = int(row["runs"][1]["relief"]["command"] is not None)
    flags["abort"] = int(a["intervention"]["abort"] is not None)
    for name,x in zip(amp.MODES,row["runs"],strict=True):
        def put(k,value):
            flags[name+"_"+k] = int(value)
        put("safe",amp.v.safe(x))
        put("success",x["success"])
        put("collision",x["collision"])
        put("high",x["peak"]>2)
        put("release_failure",not x["released"])
        put("safe_loss",amp.v.safe(a) and not amp.v.safe(x))
        put("strict_loss",a["success"] and not x["success"])
        put("new_collision",not a["collision"] and x["collision"])
        put("new_high",a["peak"]<=2<x["peak"])
        put("new_release_failure",a["released"] and not x["released"])
        if x["relief"]["candidate"] is not None:
            z = t.analyze(args,x,x["observed"])
            events[name] = z
            put("breach",z["breach"] is not None)
            put("short",z["breach"] is not None and
                (z["after_onset_lead_ms"] is None or z["after_onset_lead_ms"]<=20))
        elif x["observed"]:
            raise ValueError("unexpected samples")
    return flags,events


def summarize(folder,split):
    total,groups,cases = Counter(),{},[]
    blocks = {seed:Counter() for seed in SEEDS[split]}
    for i,args in enumerate(jobs(split)):
        row = json.loads(lzma.decompress((folder/f"{i:03}.json.xz").read_bytes()))
        stats,events = check(row,args)
        total.update(stats)
        blocks[args[4]].update(stats)
        groups.setdefault(f"{args[1]}_{args[2]}",Counter()).update(stats)
        if events:
            cases.append(dict(args=args,events=events))
    ix = np.random.default_rng(634).integers(len(blocks),size=(10000,len(blocks)))
    delta = {}
    for name in ("half","full"):
        d = np.array([x[name+"_safe"]-x["stock_safe"] for x in blocks.values()])
        delta[name] = np.quantile(d[ix].sum(1),[.025,.975]).tolist()
    return dict(total=total,items=groups,cases=cases,safe_delta95=delta)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--split",choices=SEEDS,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.read:
        tasks = [(row,args.out/f"{i:03}.json.xz") for i,row in enumerate(jobs(args.split))]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(collect,tasks))
    amp.f.live.m.write(args.out/"summary.json",summarize(args.read or args.out,args.split))
