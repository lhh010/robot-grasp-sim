"""Evaluator-only outcome breakdown; no controller selection or tuning."""
import argparse
from collections import Counter
from pathlib import Path

from robot_grasp.so101 import carry_intervention as v


def key(row):
    return "/".join(str(x) for x in row["args"][1:])


def audit(rows):
    result={}
    for i,mode in enumerate(v.MODES):
        counts=Counter()
        cases={name:[] for name in ("strict_loss","new_collision","new_high","new_release_failure","unsafe_exit",
                                    "remaining_collision","nominal_rescue_aborted")}
        for row in rows:
            v.verify(row,v.MODES)
            if not row["runs"]: continue
            b,r=row["runs"][0],row["runs"][i]
            t=r["intervention"]["alarm"]["first"]
            event=b["telemetry"]["events"].get("jaw_collision")
            stopped=r["intervention"]["abort"] is not None
            tags=dict(strict_loss=b["success"] and not r["success"],
                      new_collision=r["collision"] and not b["collision"],
                      new_high=r["peak"]>2>=b["peak"],
                      new_release_failure=b["released"] and not r["released"],
                      unsafe_exit=stopped and not v.safe(r),
                      remaining_collision=r["collision"],
                      nominal_rescue_aborted=stopped and r["nominal_success"] and not b["success"])
            for name,yes in tags.items():
                if yes: cases[name].append(key(row))
            if t:
                pre=[x for x in r["telemetry"]["trace"] if x[0]<=t["step"]]
                reference=[x for x in b["telemetry"]["trace"] if x[0]<=t["step"]]
                assert pre==reference
                counts["prefix_equal"]+=1
            if event:
                k="miss" if t is None else "late" if t["step"]>=event["step"] else "timely" if event["step"]-t["step"]>=50 else "short"
                counts["baseline_collision_"+k]+=1
                counts["remaining_collision_"+k]+=int(r["collision"])
            if not stopped: continue
            counts["aborts"]+=1
            counts["abort_"+t["phase"]]+=1
            counts["safe_low_load"]+=int(v.safe(r) and r["peak"]<=2)
            counts["unsafe_collision"]+=int(r["collision"])
            counts["unsafe_unreleased"]+=int(not r["released"])
            counts["unsafe_separation"]+=int(r["gap"]<.05)
            counts["unsafe_unsettled"]+=int(len(r["rest"])!=50 or any(load<=.1 or speed>.01 for load,speed in r["rest"]))
            counts["abort_high_load"]+=int(r["peak"]>2)
            counts["abort_nominal_success"]+=int(r["nominal_success"])
            # Carry-stage table load is evaluator truth; no source packet contains this value.
            carry=[x for x in r["telemetry"]["trace"] if x[1]=="carry" and x[6]>.1 and x[7]<10.]
            counts["carry_table_contact_before_alarm"]+=int(any(x[0]<=t["step"] for x in carry))
            counts["carry_table_contact_after_alarm"]+=int(any(x[0]>t["step"] for x in carry))
        result[mode]=dict(counts=dict(counts),cases=cases)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",required=True,choices=v.SIZES)
    p.add_argument("--read",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    v.f.live.m.write(a.out,audit(v.load(a.read,a.split)))


if __name__=="__main__":
    main()
