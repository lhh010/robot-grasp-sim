"""Paired success, damage and collision comparisons for the bounded correction."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import yaw_residual as exp


def summarize(rows):
    exp.validate(rows)
    by_mode = {}
    for r in rows:
        by_mode.setdefault(r["mode"], {})[r["seed"],r["item"]] = r
    keys = [(s,i) for s in exp.SEEDS for i in exp.ct.ITEMS]
    groups = {m:[members[k] for k in keys] for m,members in by_mode.items()}
    for m, rr in groups.items():
        print(m, "success", sum(r["success"] for r in rr), "collision",
              sum(r["collision"] for r in rr), "reason", dict(Counter(r["reason"] for r in rr)))
    resample = np.random.default_rng(450).integers(0, len(exp.SEEDS), (10000,len(exp.SEEDS)))

    def interval(b):
        seed_means = b.reshape(len(exp.SEEDS), -1).mean(axis=1)
        ci = np.quantile(100*seed_means[resample].mean(axis=1), [.025,.975])
        return [round(float(x),2) for x in [100*seed_means.mean(),*ci]]

    for i in range(3):
        before, after = groups[f"yaw_nopose_{i}"], groups[f"bounded_{i}"]
        print("draw",i,"vs no-local-pose")
        for attr in ("success","collision","damage","IK"):
            def flag(r):
                return int(r["reason"]==attr) if attr in ("damage","IK") else int(r[attr])
            d = np.array([flag(a)-flag(b) for b,a in zip(before,after)])
            print(attr, "added", int((d==1).sum()), "removed", int((d==-1).sum()),
                  "delta and fixture interval pp", interval(d),
                  "changed", [(k, int(v)) for k,v in zip(keys,d) if v])
        print("headings clamped",sum(r["heading_clamped"] for r in after),
              "caps",sum(r["cap_hit"] for r in after),"action bounds",sum(r["action_bound_hit"] for r in after),
              "median abs delta deg",round(float(np.median([abs(r["delta_deg"]) for r in after])),4))
        for item in exp.ct.ITEMS:
            p = [(b,a) for b,a in zip(before,after) if a["item"]==item]
            print(item, "success",sum(b["success"] for b,a in p),sum(a["success"] for b,a in p),
                  "collision",sum(b["collision"] for b,a in p),sum(a["collision"] for b,a in p))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path)
    p=parser.parse_args().file
    with (gzip.open if p.suffix==".gz" else open)(p,"rt",encoding="utf-8") as f:
        summarize(json.load(f))
