"""Shift a known mug's planned grasp away from a depth-estimated box, not its pose."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.robots.continuous_control import decode
from robot_grasp.robots.robot_bench import Trial
from robot_grasp.so101 import mug_approach_gap as gap

wrist, base, vision, depth = gap.wrist, gap.base, gap.vision, gap.depth
OFFSETS_MM = (3., 5., 7.)
DEV = (5450300, 5450301)
HOLDOUT = tuple(range(5510500, 5510510))


def away(est, box, mm):
    v=np.array([est.x_m-box.x,est.y_m-box.y],float)
    n=np.linalg.norm(v)
    if not np.isfinite(n) or n<.001 or not np.isfinite(mm) or mm<0 or mm>max(OFFSETS_MM):
        raise ValueError("unusable offset direction or magnitude")
    return tuple(v*(mm/(1000*n)))


def rank(data):
    return min(data[k] for k in ("box_open_mm","box_close_mm","cup_open_mm"))


def try_offsets(e, est, box):
    results={}
    for mm in OFFSETS_MM:
        shift=away(est,box,mm)
        rows,paths={},{}
        for yaw in wrist.CANDIDATES:
            e.wrist_deg=yaw
            try:
                p=list(Trial.plan(e,pick_shift=shift))
            except ValueError as exc:
                if not str(exc).startswith("IK at"):
                    raise
                rows[yaw]={"minimum":None,"reason":"IK"}
                continue
            s=gap.check_path(e,p,.064)
            rows[yaw]=dict(s,minimum=rank(s))
            paths[yaw]=p
        results[mm]=rows
        chosen=wrist.select({a:s["minimum"] for a,s in rows.items()})
        if chosen is not None:
            return mm,chosen,paths[chosen],results
    return None,None,None,results


def run_lane(e,c,seed,est,action,name,width,yaw,path,offset=0.):
    r=gap.trial(e,c,seed,est,action,name,width,yaw,path)
    if r["attempted"]:
        parts=[] if e.pre_handover is None else [f["label"] for f in e.pre_handover["fingers"]]
        r.update(offset_mm=offset,handover_parts=parts,body_pair=parts==["body","body"])
        r["strict_body_clean"]=r["clean"] and r["body_pair"]
    else:
        r["strict_body_clean"]=False
    return r


def run_job(job,weights):
    c,seed=job
    with patch.object(vision.prior.bench,"Trial",gap.ApproachTrial):
        e=vision.make_scene(c.scene)
    with mj.Renderer(e.m,vision.PIXELS,vision.PIXELS) as renderer:
        est,why,_,fit=depth.observe_pose_and_box(e,renderer,c,seed)
    initial=e.initial_gap_mm()
    row=dict(case=c.name,seed=seed,initial_gap_mm=initial)
    if initial is not None and initial<0:
        return dict(row,status="invalid")
    if est is None:
        return dict(row,status="cup abstention",why=why)
    status,box=fit
    action=base.infer(base.context(base.TARGET,"mug",(est.x_m,est.y_m),est.yaw_deg),weights,"adapt_15")
    args=(e,c,seed,est,action)
    narrow_w=shifted_mm=None
    shifted_yaw=shifted_path=None
    zero=0. if status=="empty" else None
    zero_path=None
    narrow_scores,offset_scores={},{}
    if status=="box":
        probe=gap.scratch_fixture(box,est)
        scores,paths=wrist.analyze(probe,action)
        zero=wrist.select({a:r["minimum"] for a,r in scores.items()})
        zero_path=paths.get(zero)
        if zero is None:
            narrow_w,narrow_yaw,narrow_scores=gap.best_narrow(probe,paths)
            probe.action=decode(action)
            shifted_mm,shifted_yaw,shifted_path,offset_scores=try_offsets(probe,est,box)
    baseline=run_lane(*args,"optical64",.064,zero,zero_path)
    narrow=baseline.copy() if narrow_w is None else run_lane(*args,"narrow",narrow_w,narrow_yaw,paths[narrow_yaw])
    offset=baseline.copy() if shifted_mm is None else run_lane(*args,"offset64",.064,shifted_yaw,shifted_path,shifted_mm)
    narrow["mode"],offset["mode"]="narrow","offset64"
    return dict(row,status="evaluated",optical_status=status,box=asdict(box) if box else None,
                estimate=asdict(est),action=action.tolist(),narrow_scores=narrow_scores,offset_scores=offset_scores,
                optical64=baseline,narrow=narrow,offset64=offset)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("development","holdout"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3,choices=range(1,5))
    a=p.parse_args()
    seeds=DEV if a.split=="development" else HOLDOUT
    with np.load(base.OUT/"actors.npz",allow_pickle=False) as f:
        fn=partial(run_job,weights=dict(f))
    jobs=[(c,s) for c in gap.CASES for s in seeds]
    if a.workers==1:
        rows=list(map(fn,jobs))
    else:
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(fn,jobs))
    a.out.mkdir(parents=True,exist_ok=True)
    for i in range(0,len(rows),4):
        base.write_json(a.out/f"{a.split}_{i//4+1:02}.json",rows[i:i+4])
    base.write_json(a.out/f"{a.split}_protocol.json",dict(seeds=seeds,cases=[asdict(c) for c in gap.CASES],
        offsets_mm=OFFSETS_MM,wrist_deg=wrist.CANDIDATES,open_m=.064,
        minimum_mm=wrist.MIN_MM,cup_minimum_mm=gap.CUP_MARGIN_MM))

if __name__=="__main__":
    main()
