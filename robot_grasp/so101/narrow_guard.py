"""Unchanged alpha.50 controller under increased narrow-box loading."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import descent_guard as g

a = g.a
MASSES = (145,150,155)
SIZES = {"dev": ((36,38),(38,40)), "holdout": ((35,37),(37,39),(39,41))}
SEEDS = {"dev":range(9101000,9101002), "holdout":range(9100100,9100112)}


def jobs(split):
    return [(split,"box",w,h,k,m) for w,h in SIZES[split] for k in SEEDS[split] for m in MASSES]


def case(row,args):
    x=g.case(row,args)
    if "guard" not in x:
        return x
    for m in g.MODES:
        r=a.run_of(row,m)
        bad=r["contacts_bad"]
        other=any(set(v["bodies"])!={"jaw_l","jaw_r"} for v in bad)
        if bool(bad)!=r["collision"]:
            raise ValueError("collision accounting")
        x[m]["other"]=other
        x[m]["place"]=any(z[1]=="place" for z in r["telemetry"]["trace"])
    return x


def detail(cases):
    pairs=[x for x in cases if "guard" in x]
    fired=[x for x in pairs if x["trigger"]]
    out=dict(n=len(cases),paired=len(pairs),triggered=len(fired),
             false_stops=sum(x["early_slow"]["success"] for x in fired))
    for m in g.MODES:
        rows=[x[m] for x in pairs]
        out[m]=dict(jaw=sum(bool(r["jaw"]) for r in rows),
                    **{k:sum(r[k] for r in rows) for k in
                       ("place","strict","success","alarm","stop","safe","released","high","collision","other")},
                    withdrawal=Counter(r["withdrawal"] for r in rows))
    seeds=sorted({x["args"][4] for x in cases})
    ix=np.random.default_rng(910).integers(len(seeds),size=(10000,len(seeds)))
    for k in ("jaw","other","safe"):
        added=[x["args"] for x in pairs if x["guard"][k] and not x["early_slow"][k]]
        lost=[x["args"] for x in pairs if x["early_slow"][k] and not x["guard"][k]]
        delta=Counter(x[4] for x in added)
        delta.subtract(x[4] for x in lost)
        diffs=np.array([delta[v] for v in seeds])
        out[k+"_delta"]=dict(added=added,removed=lost,
                            interval=np.quantile(diffs[ix].sum(1),[.025,.975]).tolist())
    return out


def analyze(rows,expected):
    report=a.summarize(rows,expected,case,g.MODES,(("guard","early_slow"),),910)
    cases=report["cases"]
    report["effects"]=detail(cases)
    for attr,index in (("mass",-1),("width",2)):
        report[attr]={str(v):detail([x for x in cases if x["args"][index]==v])
                      for v in sorted({x["args"][index] for x in cases})}
    return report


def history():
    root=Path("experiments/descent_guard/holdout")
    rows=a.shards(root)
    previous=json.loads((root/"summary.json").read_bytes())
    actual=g.analyze(rows,g.jobs("holdout"))
    if g.t.d.c.canonical(actual)!=g.t.d.c.canonical(previous):
        raise ValueError("alpha.50 archive changed")
    return analyze(rows,g.jobs("holdout"))["effects"]


if __name__=="__main__":
    a.main(g.collect,jobs,analyze,history)
