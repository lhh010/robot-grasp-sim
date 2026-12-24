"""R4b paired stationary obstacle-channel hole diagnostic, no execution."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import gzip
import json

import mujoco as mj
import numpy as np

from robot_grasp.so101 import box_geometry_swap as swap

depth, vision = swap.depth, swap.vision
N = vision.PIXELS
SIDES = (44, 60)
LANES = ("primary", "secondary", "both", "off_target")
SEEDS = {"dev": tuple(range(5811000, 5811004)), "holdout": tuple(range(5810100, 5810112))}
Z_BAND = (.008, .055)
UNDERFIT_M = .001


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def state_digest(e):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    data = np.empty(mj.mj_stateSize(e.m, spec))
    mj.mj_getState(e.m, e.d, data, spec)
    return digest(data)


def projected_center(box, pos, mat, fov):
    xy = depth.corners(box)
    vertices = np.array([(x, y, z) for x, y in xy for z in (0., box.upper)])
    local = (vertices-pos)@mat
    if np.any(local[:,2]>=0):
        raise ValueError("box behind camera")
    focal = N/(2*np.tan(np.deg2rad(fov/2)))
    pixels = np.c_[-focal*local[:,1]/(-local[:,2]), focal*local[:,0]/(-local[:,2])] + (N-1)/2
    return (pixels.min(axis=0)+pixels.max(axis=0))/2


def square_mask(center, side):
    if not 0 < side <= N:
        raise ValueError("invalid mask side")
    lo = np.clip(np.floor(np.asarray(center)-side/2+.5).astype(int), 0, N-side)
    r,c = (int(i) for i in lo)
    mask = np.zeros((N,N), bool)
    mask[r:r+side,c:c+side] = True
    return mask, [r,c,r+side,c+side]


def far_corner(center, side):
    candidates = np.array(list(product((side/2, N-side/2), repeat=2)))
    return candidates[np.argmax(np.linalg.norm(candidates-center,axis=1))]


def relevant_rays(center, pos, mat, fov):
    """Ray/AABB intersection; independent of whether a measured depth exists."""
    focal = N/(2*np.tan(np.deg2rad(fov/2)))
    axis = (np.arange(N)-(N-1)/2)/focal
    cc,rr = np.meshgrid(axis,-axis)
    ray = np.stack((cc,rr,-np.ones_like(cc)),axis=-1)@mat.T
    low = np.r_[np.asarray(center)-depth.ROI,Z_BAND[0]]
    high = np.r_[np.asarray(center)+depth.ROI,Z_BAND[1]]
    with np.errstate(divide="ignore",invalid="ignore"):
        a = (low-pos)/ray
        b = (high-pos)/ray
    parallel = np.abs(ray)<1e-12
    outside = parallel & ((pos<low)|(pos>high))
    near = np.where(parallel,-np.inf,np.minimum(a,b))
    far = np.where(parallel,np.inf,np.maximum(a,b))
    return (~outside.any(axis=-1)) & (np.maximum(near.max(axis=-1),0.) <= far.min(axis=-1))


def local_xy(xy, box):
    c,s = np.cos(box.yaw),np.sin(box.yaw)
    return (xy-[box.x,box.y])@np.array([[c,-s],[s,c]])


def visible_box(world, truth):
    if truth is None:
        return np.zeros(world.shape[:2],bool)
    xy = local_xy(world[...,:2],truth)
    # Tiny raster numeric tolerance only; exclude table plane points.
    return ((np.abs(xy[...,0])<=truth.hx+1e-6)&(np.abs(xy[...,1])<=truth.hy+1e-6)&
            (world[...,2]>.001)&(world[...,2]<=truth.upper+1e-6))


def protrusion(fit, truth):
    xy = np.abs(local_xy(depth.corners(truth), fit))-[fit.hx,fit.hy]
    return float(1000*max(0.,xy.max(),truth.upper-fit.upper))


def classify(opt, truth):
    status, box = opt
    row = dict(status=status,fit=None if box is None else asdict(box))
    if status=="box":
        if truth is None:
            label="false_box"
        else:
            row["protrusion_mm"]=protrusion(box,truth)
            label="underfit" if row["protrusion_mm"]>1000*UNDERFIT_M else "box"
    elif status=="empty":
        label="false_empty" if truth else "empty"
    else:
        label="unknown"
    return dict(row,label=label)


def hypothetical(e):
    a = np.deg2rad(e.yaw-78)
    x,y = e.start+.041*np.array([np.cos(a),np.sin(a)])
    return depth.Box(float(x),float(y),.032,.006,.006,float(a))


def grade_views(views, estimate, truth, target, side=0, lane="clean"):
    center=np.array([estimate.x_m,estimate.y_m])
    observed=[];audit=[]
    for i,(world,pos,mat,fov) in enumerate(views):
        p=projected_center(target,pos,mat,fov)
        region=relevant_rays(center,pos,mat,fov)
        boxpix=visible_box(world,truth)
        apply=lane in ("both","off_target") or lane==("primary" if i==0 else "secondary")
        selected=far_corner(p,side) if lane=="off_target" else p
        mask,bounds=square_mask(selected,side) if apply else (np.zeros(world.shape[:2],bool),None)
        masked=world.copy()
        masked[mask]=np.nan
        invalid=~np.isfinite(masked[...,2])
        obs=depth.one_view(masked,center,estimate.yaw_deg,pos,mat,fov)
        observed.append(obs)
        audit.append(dict(camera=depth.CAMERA_NAMES[i],target_rc=p.tolist(),
                          mask_center_rc=selected.tolist() if apply else None,bounds=bounds,
                          mask_pixels=int(mask.sum()),invalid_pixels=int(invalid.sum()),
                          total_pixels=int(mask.size),relevant_rays=int(region.sum()),
                          invalid_relevant=int((invalid&region).sum()),
                          visible_box_pixels=int(boxpix.sum()),masked_box_pixels=int((mask&boxpix).sum()),
                          raw_world_sha=digest(world),masked_world_sha=digest(masked),
                          observation=classify(obs,truth)))
    opt=depth.fuse_obstacle(*observed)
    return opt, dict(views=audit,fused=classify(opt,truth))


def evaluate(item):
    c,seed=item
    e=depth.wrist.make_scene(c)
    captures=[]
    original=depth.get_views
    def capture(env,renderer):
        before=state_digest(env)
        views=original(env,renderer)
        if before!=state_digest(env):
            raise RuntimeError("obstacle capture changed state")
        captures.append((before,views))
        return views
    steps=0
    def reject_step(*args,**kwargs):
        nonlocal steps
        steps+=1
        raise RuntimeError("unexpected arm motion in perception-only experiment")
    with patch.object(e.arm,"step",reject_step), patch.object(depth,"get_views",capture):
        with mj.Renderer(e.m,N,N) as renderer:
            estimate,why,old_views,old_fit=depth.observe_pose_and_box(e,renderer,c,seed)
    truth=swap.true_box(e) if e.neighbor else None
    row=dict(case=c.name,seed=seed,cup=None if estimate is None else asdict(estimate),
             cup_reason=why,truth=asdict(truth) if truth else None,arm_steps=steps,
             start=e.start.tolist(),yaw=e.yaw)
    if estimate is None:
        return dict(row,missing_cup=True)
    if len(captures)!=1:
        raise RuntimeError("expected one intact obstacle capture pair")
    initial,views=captures[0]
    hashes=[digest(v[0]) for v in views]
    target=truth if truth else hypothetical(e)
    fit,clean=grade_views(views,estimate,truth,target)
    parity=(fit==old_fit and [a["observation"] for a in clean["views"]]==[classify(v,truth) for v in old_views])
    modes={"clean":clean}
    for side in SIDES:
        for lane in LANES:
            _,modes[f"{side}_{lane}"]=grade_views(views,estimate,truth,target,side,lane)
    return dict(row,missing_cup=False,target=asdict(target),clean_parity=parity,modes=modes,
                state_unchanged=initial==state_digest(e),source_unchanged=hashes==[digest(v[0]) for v in views])


def check_modes(modes, labels):
    if set(modes) != set(labels):
        raise ValueError("mode manifest mismatch")
    for name, result in modes.items():
        if tuple(v["camera"] for v in result["views"]) != tuple(depth.CAMERA_NAMES):
            raise ValueError(f"camera manifest mismatch in {name}")


def summarize(rows,split):
    wanted={(c.name,s) for c in swap.CASES for s in SEEDS[split]}
    if len(rows)!=len(wanted) or {(r["case"],r["seed"]) for r in rows}!=wanted:
        raise ValueError("incomplete cohort")
    labels=("clean",*(f"{s}_{l}" for s in SIDES for l in LANES))
    overall={k:Counter() for k in labels}
    by_case={c.name:{k:Counter() for k in labels} for c in swap.CASES}
    integrity=Counter()
    examples=[]
    for row in rows:
        integrity.update(assigned=1,arm_steps=row["arm_steps"],missing_cup=row["missing_cup"])
        if row["missing_cup"]:
            for mode in labels:
                overall[mode].update(assigned=1,missing_cup=1)
                by_case[row["case"]][mode].update(assigned=1,missing_cup=1)
            continue
        check_modes(row["modes"], labels)
        integrity.update(parity_fail=not row["clean_parity"],state_changed=not row["state_unchanged"],
                         source_changed=not row["source_unchanged"])
        clean=row["modes"]["clean"]["fused"]["label"]
        for mode,result in row["modes"].items():
            fused=result["fused"]["label"]
            stat=Counter(assigned=1,**{fused:1})
            stat.update(box_scene=row["truth"] is not None,clear_scene=row["truth"] is None,
                        new_false_empty=fused=="false_empty" and clean!="false_empty",
                        new_underfit=fused=="underfit" and clean!="underfit",
                        clean_box_to_unknown=clean=="box" and fused=="unknown",
                        clean_empty_to_unknown=clean=="empty" and fused=="unknown")
            for view in result["views"]:
                label=view["camera"]
                stat.update({label+"_"+view["observation"]["label"]:1})
                integrity.update(over_global_gate=view["invalid_pixels"]>.04*view["total_pixels"],
                                 no_relevant_rays=view["relevant_rays"]==0)
            overall[mode].update(stat);by_case[row["case"]][mode].update(stat)
            if stat["new_false_empty"] or stat["new_underfit"]:
                examples.append(dict(case=row["case"],seed=row["seed"],mode=mode,clean=clean,fused=fused,
                                     view_labels=[v["observation"]["label"] for v in result["views"]]))
    good=not any(integrity[k] for k in ("missing_cup","arm_steps","parity_fail","state_changed","source_changed","over_global_gate","no_relevant_rays"))
    return dict(overall=overall,by_case=by_case,integrity=integrity,admit_holdout=bool(good),adverse_examples=examples)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--read",type=Path)
    p.add_argument("--dev-summary",type=Path)
    a=p.parse_args()
    if a.split=="holdout" and (a.dev_summary is None or not json.loads(a.dev_summary.read_text())["admit_holdout"]):
        p.error("holdout requires dev integrity")
    if a.read:
        rows=json.loads(gzip.decompress(a.read.read_bytes()) if a.read.suffix==".gz" else a.read.read_bytes())
    else:
        jobs=[(c,s) for s in SEEDS[a.split] for c in swap.CASES]
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(evaluate,jobs))
    a.out.mkdir(parents=True,exist_ok=True)
    swap.base.write_json(a.out/"rows.json",rows)
    swap.base.write_json(a.out/"summary.json",summarize(rows,a.split))


if __name__=="__main__":
    main()
