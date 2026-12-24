"""Stationary overlapping XY-window common-missing score; v0.72 shadow test."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import gzip
import json
import numpy as np
from robot_grasp.so101 import visibility_spatial as spatial

vis, swap = spatial.vis, spatial.swap
SEEDS = {"dev": tuple(range(5841000, 5841004)), "holdout": tuple(range(5840100, 5840112))}
THRESHOLDS = (0., .05, .10, .15, .20, .30, .40, .50, .60, .70, .80, .90)
CENTERS = tuple(range(-60, 61, 10))
MIN_JOINT = 500
HALF_MM = 10


def window_score(xy_mm, joint, blind, *, centers=CENTERS, min_joint=MIN_JOINT):
    """Exact half-open windows from retained lattice; no nominal tile denominator."""
    if (xy_mm.ndim != 2 or xy_mm.shape[1] != 2 or joint.shape != (len(xy_mm),)
            or blind.shape != joint.shape or np.any(blind & ~joint)):
        raise ValueError("inconsistent point indicators")
    # Integer-millimeter histogram collapses Z; summed areas count exact samples.
    lo = min(centers) - HALF_MM
    hi = max(centers) + HALF_MM
    xy = xy_mm.astype(int) - lo
    if not np.array_equal(xy_mm, xy_mm.astype(int)) or np.any(xy < 0) or np.any(xy >= hi-lo):
        raise ValueError("window grid does not cover lattice")
    side = hi-lo
    flat = xy[:, 0] * side + xy[:, 1]
    def sat(mask):
        grid = np.bincount(flat[mask], minlength=side*side).reshape(side,side)
        return np.pad(grid.cumsum(0).cumsum(1), ((1,0),(1,0)))
    possible, support, missing = (sat(mask) for mask in (np.ones(len(xy),bool),joint,blind))
    def count(a,x,y):
        i,j=x-HALF_MM-lo,y-HALF_MM-lo
        u,v=i+2*HALF_MM,j+2*HALF_MM
        return int(a[u,v]-a[i,v]-a[u,j]+a[i,j])
    winner = None
    eligible=0
    for x in centers:
        for y in centers:
            n,j,b=(count(a,x,y) for a in (possible,support,missing))
            if j < min_joint or 2*j < n:
                continue
            eligible += 1
            if winner is None or b*winner["joint"] > winner["missing"]*j:
                winner=dict(center_mm=[x,y],possible=n,joint=j,missing=b)
    return dict(score=None if winner is None else winner["missing"]/winner["joint"],
                eligible_windows=eligible,total_windows=len(centers)**2,winner=winner)


def observation(center, views, original):
    base=original(center,views)
    p=vis.points(center)
    inside=[];bad=[];stats=[]
    for valid,pos,mat,fov in views:
        r,c,ok=vis.projected_indices(p,pos,mat,fov,valid.shape)
        m=np.zeros(len(p),bool);m[ok]=~valid[r[ok],c[ok]]
        inside.append(ok);bad.append(m)
        stats.append(dict(in_frame=int(ok.sum()),invalid=int(m.sum())))
    joint=inside[0]&inside[1];blind=joint&bad[0]&bad[1]
    n,b=int(joint.sum()),int(blind.sum())
    check=dict(grid_points=len(p),joint_in_frame=n,both_invalid=b,score=None if not n else b/n,views=stats)
    if check != base:
        raise RuntimeError("global visibility parity failed")
    mm=(p[:,:2]-np.asarray(center)[:2])*1000
    xy=np.rint(mm).astype(int)
    if not np.allclose(mm,xy,rtol=0,atol=1e-7):
        raise RuntimeError("unexpected lattice")
    return {**base,"local":window_score(xy,joint,blind),"global_parity":True}


def evaluate(item):
    original=vis.visibility
    def score(center,views):
        return observation(center,views,original)
    with patch.object(vis,"visibility",score):
        return spatial.evaluate(item)


def label_after(label, score, threshold):
    if label in ("empty","false_empty") and (score is None or score>threshold):
        return "unknown"
    return label


def metrics(rows, threshold):
    overall={m:Counter() for m in spatial.MANIFEST}
    by_case={c.name:{m:Counter() for m in spatial.MANIFEST} for c in swap.CASES}
    integrity=Counter()
    events=[]
    score_lists={m:[] for m in spatial.MANIFEST}
    true_clear_corner=[]
    for row in rows:
        for mode,spec in spatial.MANIFEST.items():
            if row["missing_cup"]:
                stat=Counter(assigned=1,missing_cup=1)
            else:
                rec=row["modes"][mode]
                base,old=rec["fused"]["label"],rec["guard"]["label"]
                clean=row["modes"]["clean"]["fused"]["label"]
                local=rec["visibility"]["local"]
                score=local["score"]
                new=label_after(old,score,threshold)
                clear=row["truth"] is None
                control=spec[3]=="control"
                stat=Counter(assigned=1,box_scene=not clear,clear_scene=clear,
                    **{"base_"+base:1,"old_"+old:1,"new_"+new:1},
                    old_blocked=base=="false_empty" and old=="unknown",
                    extra_blocked=old=="false_empty" and new=="unknown",
                    residual=new=="false_empty",
                    control_refusal=clear and base=="empty" and new=="unknown" and control,
                    extra_control_refusal=clear and old=="empty" and new=="unknown" and control,
                    target_clear_refusal=clear and base=="empty" and new=="unknown" and not control,
                    extra_target_clear_refusal=clear and old=="empty" and new=="unknown" and not control,
                    new_underfit=base=="underfit" and clean!="underfit",
                    nonempty_changed=old not in ("empty","false_empty") and new!=old,
                    unsupported=score is None)
                integrity.update(global_parity_fail=not rec["visibility"]["global_parity"])
                if score is not None:
                    score_lists[mode].append(score)
                    if clear and mode=="60_corner":true_clear_corner.append(score)
                if new!=old or stat["residual"] or stat["new_underfit"] or stat["control_refusal"]:
                    events.append(dict(seed=row["seed"],case=row["case"],mode=mode,base=base,
                        old=old,new=new,local=local,global_score=rec["visibility"]["score"]))
            overall[mode].update(stat);by_case[row["case"]][mode].update(stat)
    totals=Counter();novel=Counter()
    for m,s in overall.items():
        totals.update(s)
        if spatial.MANIFEST[m][3]=="novel":novel.update(s)
    gate=novel["old_false_empty"]>0 and not any(totals[k] for k in
        ("residual","control_refusal","new_underfit","nonempty_changed","unsupported","missing_cup"))
    gate=gate and not integrity["global_parity_fail"]
    def stats(v):
        return dict(n=len(v),min=min(v) if v else None,max=max(v) if v else None,
                    median=float(np.median(v)) if v else None)
    return dict(threshold=threshold,pass_gate=bool(gate),overall=overall,by_case=by_case,
        totals=totals,novel_totals=novel,novel_extra_exercised={m:bool(overall[m]["old_false_empty"])
          for m,spec in spatial.MANIFEST.items() if spec[3]=="novel"},
        integrity=integrity,events=events,local_scores={m:stats(v) for m,v in score_lists.items()},
        true_clear_60_corner=stats(true_clear_corner))


def summary(rows,split,frozen=None):
    with patch.object(spatial,"SEEDS",SEEDS):
        base=spatial.summary(rows,split)
    if split=="dev":
        sweep=[metrics(rows,t) for t in THRESHOLDS]
        feasible=[r for r in sweep if r["pass_gate"]]
        selected=feasible[-1] if feasible else None
        return dict(split=split,base=base,selected=selected,admit_holdout=bool(base["integrity_ok"] and selected),
            threshold_sweep=[dict(threshold=r["threshold"],pass_gate=r["pass_gate"],totals=r["totals"],
                novel_totals=r["novel_totals"]) for r in sweep],
            # One fixed diagnostic for failed development, not a selected threshold.
            diagnostic=metrics(rows,.30))
    if frozen not in THRESHOLDS:
        raise ValueError("invalid frozen threshold")
    selected=metrics(rows,frozen)
    return dict(split=split,base=base,selected=selected,pass_gate=bool(base["integrity_ok"] and selected["pass_gate"]))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--read",type=Path);p.add_argument("--dev-summary",type=Path);a=p.parse_args()
    frozen=None
    if a.split=="holdout":
        d=json.loads(a.dev_summary.read_text()) if a.dev_summary else {}
        if d.get("split")!="dev" or not d.get("admit_holdout"):p.error("frozen passing dev required")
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
