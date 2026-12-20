"""Report paired IK fallback effects and separate plan-conditioned probes."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from robot_grasp.so101 import yaw_ik_guard as exp


def load(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",encoding="utf-8") as f:
        return json.load(f)


def summarize(data, targeted):
    exp.validate(data)
    fresh=[r for r in data if r["split"]=="fresh"]
    for draw in range(3):
        block=[r for r in fresh if r["draw"]==draw]
        groups={p: {(r["seed"],r["item"]):r for r in block if r["arm_policy"]==p}
                for p in ("base","adjusted","guarded")}
        for p, rows in groups.items():
            print(draw,p,"success",sum(r["success"] for r in rows.values()),
                  "collision",sum(r["collision"] for r in rows.values()),
                  "reason",dict(Counter(r["reason"] for r in rows.values())))
        a, b=groups["adjusted"],groups["guarded"]
        print("draw",draw,"routes",dict(Counter(r["route"] for r in b.values())))
        for metric in ("success","collision","damage","IK"):
            def flag(r):
                return r["reason"] == metric if metric in ("damage","IK") else bool(r[metric])
            print(metric,"added",[k for k in b if flag(b[k]) and not flag(a[k])],
                  "removed",[k for k in b if flag(a[k]) and not flag(b[k])])
    print("v020_rule",sum(r["success"] for r in fresh if r["arm_policy"]=="v020_rule"))
    for r in data:
        if r["split"]=="development":
            print("development",r["item"],r["arm_policy"],r["reason"],r["reachability"]["completed"])
    print("targeted",len(targeted["inspected"]),
          sum(r["selected"] for r in targeted["inspected"]))
    for r in targeted["retained_rollouts"]:
        print("targeted",r["seed"],r["item"],r["arm_policy"],r["reason"],r["collision"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("regular",type=Path)
    p.add_argument("targeted",type=Path)
    a=p.parse_args()
    summarize(load(a.regular),load(a.targeted))
