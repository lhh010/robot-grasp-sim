"""Evaluator-only reasons for residual exits in the frozen withdrawal experiment."""
import argparse
from collections import Counter
from pathlib import Path

from robot_grasp.so101 import guarded_withdrawal as g


def audit(rows):
    counts=Counter();status={};unsafe=[]
    for row in rows:
        if not row["runs"]: continue
        a,b=row["runs"];w=b["withdrawal"]
        if b["intervention"]["abort"] is None: continue
        k=w["status"];n=status.setdefault(k,Counter())
        n["n"]+=1;n["old_safe"]+=g.v.safe(a);n["new_safe"]+=g.v.safe(b)
        if w["stop"]: counts[w["stop"]["reason"]]+=1
        if not g.v.safe(b):
            flags=dict(collision=b["collision"],unreleased=not b["released"],separation_short=b["gap"]<.05,
                       unsettled=len(b["rest"])!=50 or any(load<=.1 or speed>.01 for load,speed in b["rest"]))
            for flag,x in flags.items(): counts["remaining_"+flag]+=int(x)
            unsafe.append(dict(args=row["args"],withdrawal_status=k,flags=flags,terminal_gap_mm=1000*b["gap"]))
        if w["start"] is not None:
            counts["executed_from_carry"]+=int(b["intervention"]["alarm"]["first"]["phase"]=="carry")
            counts["executed_from_place"]+=int(b["intervention"]["alarm"]["first"]["phase"]=="place")
    return dict(status={k:dict(v) for k,v in status.items()},counts=dict(counts),unsafe=unsafe)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=g.SIZES,required=True);p.add_argument("--read",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    g.f.live.m.write(a.out,audit(g.load(a.read,a.split)))


if __name__=="__main__":
    main()
