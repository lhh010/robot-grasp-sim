"""Frozen v0.70 empty guard: spatial scope of small and shifted depth holes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import gzip
import json
import numpy as np
from robot_grasp.so101 import empty_visibility as vis

holes, depth, swap = vis.holes, vis.depth, vis.swap
THRESHOLD = .02
SEEDS = {"dev": tuple(range(5831000,5831004)), "holdout": tuple(range(5830100,5830112))}
# mode: (side, lane, overhead/oblique horizontal pixel offsets, category)
MANIFEST = {
    "clean": (0,"clean",(0,0),"control"),
    "44_both": (44,"both",(0,0),"positive"),
    "60_both": (60,"both",(0,0),"positive"),
    "44_corner": (44,"off_target",(0,0),"control"),
    "60_corner": (60,"off_target",(0,0),"control"),
    "28_both": (28,"both",(0,0),"novel"),
    "32_both": (32,"both",(0,0),"novel"),
    "36_both": (36,"both",(0,0),"novel"),
    "44_shift8": (44,"both",(8,-8),"novel"),
    "44_shift12": (44,"both",(12,-12),"novel"),
}


def run_grade(views, estimate, truth, target, spec, original_grade):
    side,lane,shifts,_=spec
    captured=[];centers=[];requested=[]
    original_view=depth.one_view
    original_square=holes.square_mask
    def one(world,center,heading,pos,mat,fov):
        captured.append((np.isfinite(world[...,2]),pos.copy(),mat.copy(),fov))
        centers.append(np.asarray(center).copy())
        return original_view(world,center,heading,pos,mat,fov)
    def square(center,n):
        moved=np.asarray(center)+[0,shifts[len(requested)]]
        requested.append(moved.tolist())
        return original_square(moved,n)
    with patch.object(depth,"one_view",one),patch.object(holes,"square_mask",square):
        opt,row=original_grade(views,estimate,truth,target,side,lane)
    if len(captured)!=2 or not np.array_equal(centers[0],centers[1]):
        raise RuntimeError("inconsistent view capture")
    if lane!="clean":
        if len(requested)!=2:raise RuntimeError("mask provenance incomplete")
        for view,center,shift in zip(row["views"],requested,shifts):
            view["mask_center_rc"]=center
            view["shift_columns"]=shift
    score=vis.visibility(centers[0],captured)
    new=vis.guard(opt,score,THRESHOLD)
    row.update(visibility=score,guard=holes.classify(new,truth))
    return opt,row


def evaluate(item):
    original_grade=holes.grade_views
    modes={}
    def grade(views,estimate,truth,target):
        clean_opt=None
        for name,spec in MANIFEST.items():
            opt,row=run_grade(views,estimate,truth,target,spec,original_grade)
            modes[name]=row
            if name=="clean":clean_opt=opt
        return clean_opt,modes["clean"]
    # All mode evaluation inside the stationary source/state audit of v069.
    with patch.object(holes,"SIDES",()),patch.object(holes,"grade_views",grade):
        row=holes.evaluate(item)
    if not row["missing_cup"]:
        row["modes"]=modes
    return row


def count_mode(row,name):
    if row["missing_cup"]:
        return Counter(assigned=1,missing_cup=1)
    r=row["modes"][name];clean=row["modes"]["clean"]["fused"]["label"]
    a,b=r["fused"]["label"],r["guard"]["label"]
    clear=row["truth"] is None
    return Counter(assigned=1,box_scene=not clear,clear_scene=clear,
                   **{"base_"+a:1,"guard_"+b:1},
                   blocked=a=="false_empty" and b=="unknown",
                   residual=b=="false_empty",
                   new_underfit=a=="underfit" and clean!="underfit",
                   control_refusal=clear and a=="empty" and b=="unknown" and MANIFEST[name][3]=="control",
                   target_clear_refusal=clear and a=="empty" and b=="unknown" and MANIFEST[name][3]!="control",
                   nonempty_changed=a not in ("empty","false_empty") and r["guard"]!=r["fused"])


def summary(rows,split):
    wanted={(c.name,s) for c in swap.CASES for s in SEEDS[split]}
    if len(rows)!=len(wanted) or {(r["case"],r["seed"]) for r in rows}!=wanted:
        raise ValueError("incomplete cohort")
    overall={m:Counter() for m in MANIFEST}
    by_case={c.name:{m:Counter() for m in MANIFEST} for c in swap.CASES}
    integrity=Counter()
    scores={m:[] for m in MANIFEST};protrusions={m:[] for m in MANIFEST}
    coverage={m:[[],[]] for m in MANIFEST}
    adverse=[]
    for row in rows:
        integrity.update(assigned=1,missing_cup=row["missing_cup"],arm_steps=row["arm_steps"])
        if not row["missing_cup"]:
            if set(row["modes"])!=set(MANIFEST):raise ValueError("mode manifest mismatch")
            integrity.update(parity_fail=not row["clean_parity"],state_changed=not row["state_unchanged"],
                             source_changed=not row["source_unchanged"])
        for m,spec in MANIFEST.items():
            stat=count_mode(row,m)
            overall[m].update(stat);by_case[row["case"]][m].update(stat)
            if row["missing_cup"]:continue
            r=row["modes"][m]
            v=r["visibility"]
            integrity.update(no_joint_fov=v["joint_in_frame"]==0,nonempty_changed=stat["nonempty_changed"])
            if v["score"] is not None:scores[m].append(v["score"])
            if "protrusion_mm" in r["fused"]:protrusions[m].append(r["fused"]["protrusion_mm"])
            for i,w in enumerate(r["views"]):
                integrity.update(over_global=w["invalid_pixels"]>.04*w["total_pixels"],
                                 wrong_mask_area=w["mask_pixels"]!=spec[0]**2,
                                 missing_roi=w["relevant_rays"]==0)
                if w["visible_box_pixels"]:coverage[m][i].append(w["masked_box_pixels"]/w["visible_box_pixels"])
            if stat["residual"] or stat["new_underfit"] or stat["control_refusal"]:
                adverse.append(dict(case=row["case"],seed=row["seed"],mode=m,
                                    base=r["fused"],guard=r["guard"],score=v["score"]))
    def stats(values):
        return dict(n=len(values),min=min(values) if values else None,
                    median=float(np.median(values)) if values else None,max=max(values) if values else None)
    integrity_ok=not any(integrity[k] for k in ("missing_cup","arm_steps","parity_fail","state_changed",
      "source_changed","no_joint_fov","nonempty_changed","over_global","wrong_mask_area","missing_roi"))
    novel=[m for m,spec in MANIFEST.items() if spec[3]=="novel"]
    group=Counter()
    for m in novel:group.update(overall[m])
    exercised={m:bool(overall[m]["base_false_empty"]) for m in novel}
    route_ok=integrity_ok and any(exercised.values()) and not any(
         s[k] for s in overall.values() for k in ("residual","new_underfit","control_refusal"))
    return dict(split=split,threshold=THRESHOLD,manifest=MANIFEST,integrity=integrity,integrity_ok=bool(integrity_ok),
                route_integration_admissible=bool(route_ok),novel_guard_exercised=exercised,novel_totals=group,
                overall=overall,by_case=by_case,score_ranges={m:stats(v) for m,v in scores.items()},
                protrusion_mm={m:stats(v) for m,v in protrusions.items()},
                masked_visible_box_fraction={m:[stats(v) for v in a] for m,a in coverage.items()},adverse=adverse)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--read",type=Path);p.add_argument("--dev-summary",type=Path);a=p.parse_args()
    if a.split=="holdout":
        if not a.dev_summary or not json.loads(a.dev_summary.read_text())["integrity_ok"]:p.error("dev integrity required")
    if a.read:rows=json.loads(gzip.decompress(a.read.read_bytes()) if a.read.suffix==".gz" else a.read.read_bytes())
    else:
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(evaluate,[(c,s) for s in SEEDS[a.split] for c in swap.CASES]))
    a.out.mkdir(parents=True,exist_ok=True)
    swap.base.write_json(a.out/"rows.json",rows)
    swap.base.write_json(a.out/"summary.json",summary(rows,a.split))


if __name__=="__main__":main()
