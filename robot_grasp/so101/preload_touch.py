"""Replay the original delayed channel with a shadow high-load flag."""
import argparse
from pathlib import Path

import numpy as np

from robot_grasp.so101 import place_preload as p


def first_high(trace,keep,noise,end):
    previous = None
    for j,x in enumerate(trace):
        if x[0]+20>end:
            break
        if x[1]!="place" or not keep[j]:
            previous = None
            continue
        force = np.maximum(0.,np.asarray(x[2:4])+noise[j])
        if max(force)<=2:
            previous = None
            continue
        if previous is not None and x[0]-previous==p.c.STRIDE:
            return dict(sources=[previous,x[0]],usable=x[0]+21)
        previous = x[0]
    return None


def report(rows):
    cases = []
    for row in rows:
        if not row["runs"]:
            continue
        r = row["runs"][0]
        if r["stop"]:
            continue
        keep,noise,_ = p.g.v.channel(row["args"])
        info = r["intervention"]
        end = info["planned"]["place"]
        alarm = info["abort"]
        limit = min(end,alarm["step"]-1) if alarm else end
        hit = first_high(r["telemetry"]["trace"],keep,noise,limit)
        group = "alarm" if alarm else "released" if r["released"] else "failed"
        cases.append(dict(args=row["args"],group=group,hit=hit,
                          lead_ms=2*(end+1-hit["usable"]) if hit else None))
    groups = {}
    for key in ("alarm","released","failed"):
        subset = [x for x in cases if x["group"]==key]
        ms = [x["lead_ms"] for x in subset if x["hit"]]
        groups[key] = dict(n=len(subset),hits=len(ms),min_ms=min(ms,default=None),
                           median_ms=float(np.median(ms)) if ms else None,max_ms=max(ms,default=None))
    return dict(groups=groups,early=sum(bool(r["runs"] and r["runs"][0]["stop"]) for r in rows),
                reject=sum(not r["runs"] for r in rows),cases=cases)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--root",type=Path,default=Path("experiments/place_preload"))
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    for split in p.SIZES:
        p.f.live.m.write(opt.out/(split+"_touch.json"),report(p.load(opt.root/split,split)))
