"""Reduce complete paired v0.38 shards, keeping abstentions in the denominator."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from robot_grasp.so101.mug_depth_obstacles import Box, corners


def summary(rows):
    result={}
    for name in ("all",*dict.fromkeys(r["case"] for r in rows)):
        group=[r for r in rows if name=="all" or r["case"]==name]
        valid=[r for r in group if r["status"]!="invalid initial geometry"]
        evald=[r for r in valid if r["status"]=="evaluated"]
        metrics=dict(total=len(group),valid=len(valid),cup_abstentions=len(valid)-len(evald),
                     optical_status=Counter(x["optical_status"] for x in evald))
        metrics["modes"]={}
        for mode in ("stock","oracle","optical"):
            entries=[r[mode] for r in evald]
            metrics["modes"][mode]=dict(clean=sum(r["clean"] for r in entries),
                attempted=sum(r["attempted"] for r in entries),
                obstacle_hits=sum(bool(r.get("neighbor")) for r in entries),
                any_collision=sum(bool(r.get("collision")) for r in entries),
                abstentions=len(valid)-sum(r["attempted"] for r in entries),
                reasons=Counter(r["reason"] for r in entries))
        metrics["paired_optical_vs_stock"]=Counter(
            ("clean" if r["stock"]["clean"] else "not clean")+"→"+("clean" if r["optical"]["clean"] else "not clean")
            for r in evald)
        metrics["detected_truth_box"]=sum(bool(r["estimated_box"] and r["truth_box"]) for r in evald)
        metrics["false_clear"]=sum(bool(r["truth_box"]) and r["optical_status"]=="empty" for r in evald)
        metrics["false_box"]=sum(bool(r["estimated_box"]) and not r["truth_box"] for r in evald)
        errors=[]; protrusions=[]
        for r in evald:
            if not r["estimated_box"] or not r["truth_box"]:
                continue
            t,e=Box(**r["truth_box"]),Box(**r["estimated_box"])
            c,s=np.cos(e.yaw),np.sin(e.yaw)
            dx=(corners(t)-[e.x,e.y])@np.array([[c,-s],[s,c]])
            protrusions.append(float(1000*max(np.max(np.abs(dx)-[e.hx,e.hy]),t.upper-e.upper)))
            errors.append(float(1000*np.hypot(e.x-t.x,e.y-t.y)))
        if errors:
            metrics["box_center_median_mm"]=float(np.median(errors))
            metrics["box_center_max_mm"]=max(errors)
            metrics["largest_truth_corner_outside_fit_mm"]=max(0.,max(protrusions))
            metrics["bounded_all_truth_corners"]=sum(x<=.000001 for x in protrusions)
        result[name]=metrics
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--split",default="holdout",choices=("development","holdout"))
    a=p.parse_args()
    shards=sorted(a.path.glob(f"{a.split}_[0-9][0-9].json"))
    if not shards:
        p.error("no result shards")
    rows=[r for f in shards for r in json.loads(f.read_text())]
    print(json.dumps(summary(rows),indent=2,ensure_ascii=False))

if __name__=="__main__":
    main()
