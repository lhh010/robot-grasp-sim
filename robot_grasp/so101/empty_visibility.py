"""R4b: test a calibration-only simultaneous blind-volume score on fused empty."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import gzip
import json
import numpy as np
from robot_grasp.so101 import local_depth_holes as holes

depth, swap = holes.depth, holes.swap
SEEDS = {"dev": tuple(range(5821000,5821004)), "holdout": tuple(range(5820100,5820112))}
THRESHOLDS = (0., .0005, .001, .002, .005, .01, .02, .04)
STEP = .002
INNER = .0235


def points(center):
    axis = np.arange(-depth.ROI+STEP/2, depth.ROI, STEP)
    z = np.arange(holes.Z_BAND[0]+STEP/2, holes.Z_BAND[1], STEP)
    x,y,h = np.meshgrid(axis,axis,z,indexing="ij")
    keep = x*x+y*y >= INNER*INNER
    return np.stack((x[keep]+center[0],y[keep]+center[1],h[keep]),axis=1)


def projected_indices(world, pos, mat, fov, shape):
    height,width=shape
    focal=height/(2*np.tan(np.deg2rad(fov/2)))
    local=(world-pos)@mat
    front=local[:,2]<0.
    denom=np.where(front,-local[:,2],1.)
    c=np.rint(focal*local[:,0]/denom+(width-1)/2).astype(int)
    r=np.rint(-focal*local[:,1]/denom+(height-1)/2).astype(int)
    inside=front&(c>=0)&(c<width)&(r>=0)&(r<height)
    return r,c,inside


def visibility(center, views):
    """Inputs: cup center and (validity, calibration) only, no object truth."""
    if len(views)!=2:
        raise ValueError("expected two camera views")
    p=points(center)
    inside=[];missing=[];stats=[]
    for valid,pos,mat,fov in views:
        if valid.ndim!=2 or valid.dtype!=np.bool_:
            raise ValueError("expected a bool validity image")
        r,c,ok=projected_indices(p,pos,mat,fov,valid.shape)
        bad=np.zeros(len(p),bool)
        bad[ok]=~valid[r[ok],c[ok]]
        inside.append(ok);missing.append(bad)
        stats.append(dict(in_frame=int(ok.sum()),invalid=int(bad.sum())))
    joint=inside[0]&inside[1]
    blind=joint&missing[0]&missing[1]
    n=int(joint.sum());b=int(blind.sum())
    return dict(grid_points=len(p),joint_in_frame=n,both_invalid=b,score=None if not n else b/n,views=stats)


def guard(opt, record, threshold):
    """Leave all nonempty results exactly intact; never assert a box."""
    if opt[0]=="empty" and (record["score"] is None or record["score"]>threshold):
        return "unknown_local_visibility",None
    return opt


def evaluate(item):
    original_grade=holes.grade_views
    original_view=depth.one_view
    def grade(*args,**kwargs):
        captured=[]
        center_seen=[]
        def one(world, center, heading, pos, mat, fov):
            captured.append((np.isfinite(world[...,2]),pos.copy(),mat.copy(),fov))
            center_seen.append(np.asarray(center).copy())
            return original_view(world,center,heading,pos,mat,fov)
        with patch.object(depth,"one_view",one):
            opt,row=original_grade(*args,**kwargs)
        if len(captured)!=2 or not np.array_equal(center_seen[0],center_seen[1]):
            raise RuntimeError("inconsistent obstacle observation")
        row["visibility"]=visibility(center_seen[0],captured)
        return opt,row
    with patch.object(holes,"grade_views",grade):
        return holes.evaluate(item)


def label_after(label, vis, threshold):
    # Use the same guard decision on baseline empty; label is evaluator-only.
    if label in ("empty","false_empty"):
        if guard(("empty",None),vis,threshold)[0]!="empty":
            return "unknown"
    return label


def metrics(rows, threshold):
    labels=("clean",*(f"{s}_{l}" for s in holes.SIDES for l in holes.LANES))
    overall={k:Counter() for k in labels}
    by_case={c.name:{k:Counter() for k in labels} for c in swap.CASES}
    score_sets={k:[] for k in labels}
    misses=[];changes=[]
    totals=Counter()
    for row in rows:
        for mode in labels:
            if row["missing_cup"]:
                stat=Counter(assigned=1,missing_cup=1)
            else:
                rec=row["modes"][mode]
                vis=rec["visibility"]
                old=rec["fused"]["label"]
                new=label_after(old,vis,threshold)
                score_sets[mode].append(vis["score"])
                normal_control=mode=="clean" or mode.endswith("_off_target")
                changed=old!=new
                stat=Counter(assigned=1,**{"base_"+old:1,"guard_"+new:1})
                stat.update(box_scene=row["truth"] is not None,clear_scene=row["truth"] is None,
                            blocked_false_empty=old=="false_empty" and new=="unknown",
                            new_control_refusal=old=="empty" and new=="unknown" and normal_control,
                            new_clear_hole_refusal=old=="empty" and new=="unknown" and not normal_control,
                            nonempty_changed=changed and old not in ("empty","false_empty"),
                            no_joint_fov=vis["joint_in_frame"]==0)
                if new=="false_empty":
                    misses.append(dict(seed=row["seed"],case=row["case"],mode=mode,score=vis["score"]))
                if changed:
                    changes.append(dict(seed=row["seed"],case=row["case"],mode=mode,base=old,guard=new,
                                        score=vis["score"]))
            overall[mode].update(stat);by_case[row["case"]][mode].update(stat)
            totals.update(stat)
    score_ranges={}
    for mode,values in score_sets.items():
        finite=[v for v in values if v is not None]
        score_ranges[mode]=dict(min=min(finite) if finite else None,max=max(finite) if finite else None,
                                median=float(np.median(finite)) if finite else None,missing=len(values)-len(finite))
    good=totals["base_false_empty"]>0 and not any(totals[k] for k in
          ("guard_false_empty","new_control_refusal","nonempty_changed","no_joint_fov","missing_cup"))
    return dict(threshold=threshold,overall=overall,by_case=by_case,totals=totals,score_ranges=score_ranges,
                pass_gate=bool(good),misses=misses,changes=changes)


def summary(rows, split, frozen=None):
    # Reuse exact v069 integrity and assignment checks with a scoped new seed set.
    with patch.object(holes,"SEEDS",SEEDS):
        base=holes.summarize(rows,split)
    integrity=base["admit_holdout"] and not base["integrity"]["missing_cup"]
    if split=="dev":
        trials=[metrics(rows,t) for t in THRESHOLDS]
        feasible=[v for v in trials if v["pass_gate"]]
        selected=feasible[-1] if feasible else None
        sweep=[dict(threshold=v["threshold"],totals=v["totals"],pass_gate=v["pass_gate"]) for v in trials]
        return dict(split=split,integrity=base["integrity"],base=base,threshold_sweep=sweep,selected=selected,
                    admit_holdout=bool(integrity and selected is not None))
    if frozen not in THRESHOLDS:
        raise ValueError("invalid frozen development threshold")
    selected=metrics(rows,frozen)
    return dict(split=split,integrity=base["integrity"],base=base,selected=selected,
                pass_gate=bool(integrity and selected["pass_gate"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--read",type=Path);p.add_argument("--dev-summary",type=Path)
    a=p.parse_args();frozen=None
    if a.split=="holdout":
        if a.dev_summary is None:
            p.error("holdout requires frozen development")
        d=json.loads(a.dev_summary.read_text())
        if not d["admit_holdout"] or d["split"]!="dev":
            p.error("development gate not passed")
        frozen=d["selected"]["threshold"]
    if a.read:
        rows=json.loads(gzip.decompress(a.read.read_bytes()) if a.read.suffix==".gz" else a.read.read_bytes())
    else:
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(evaluate,[(c,s) for s in SEEDS[a.split] for c in swap.CASES]))
    a.out.mkdir(parents=True,exist_ok=True)
    swap.base.write_json(a.out/"rows.json",rows)
    swap.base.write_json(a.out/"summary.json",summary(rows,a.split,frozen))


if __name__=="__main__":
    main()
