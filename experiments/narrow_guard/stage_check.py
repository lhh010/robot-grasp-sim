"""Supplement the phase-label count with actual pre-abort admission."""
import argparse
from collections import Counter
from pathlib import Path

from robot_grasp.so101 import narrow_guard as n


def entry(run):
    info=run["intervention"]
    stop=(info["abort"] or {}).get("step",float("inf"))
    if run["stop"]:
        return "lift_stop"
    if stop<=info["planned"]["carry"]:
        return "prior_abort"
    if any(x[1]=="place" and x[0]<stop for x in run["telemetry"]["trace"]):
        return "observed"
    return "no_pre_abort_sample"


def results(root,split):
    rows=n.a.shards(root)
    records=[]
    for row,args in zip(rows,n.jobs(split),strict=True):
        x=n.case(row,args)
        if "guard" not in x:
            records.append(dict(args=args,entry="reject"))
            continue
        old,new=[n.a.run_of(row,m) for m in n.g.MODES]
        group=entry(old)
        if entry(new)!=group:
            raise ValueError("pre-entry behavior differs")
        hit=x["trigger"]
        if group!="observed" and hit:
            raise ValueError("premature guard")
        jaw=x["early_slow"]["jaw"]
        records.append(dict(args=args,entry=group,trigger=hit is not None,
                            lead_ms=2*(jaw["step"]-hit["usable"]) if hit and jaw else None))
    counts={str(m):Counter(x["entry"] for x in records if x["args"][-1]==m) for m in n.MASSES}
    return dict(counts=counts,cases=records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("experiments/narrow_guard"))
    p.add_argument("--out",type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    n.g.t.d.f.live.m.write(opt.out/"entry.json",{k:results(opt.root/k,k) for k in n.SEEDS})
