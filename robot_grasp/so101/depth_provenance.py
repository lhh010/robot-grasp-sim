"""Stationary v0.73 raw measurement provenance vs finite-depth fill."""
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

holes,depth,swap=vis.holes,vis.depth,vis.swap
SEEDS={"dev":tuple(range(5851000,5851004)),"holdout":tuple(range(5850100,5850112))}
MASKS={"clean":(0,"clean"),"44_both":(44,"both"),"60_both":(60,"both"),
       "44_corner":(44,"off_target"),"60_corner":(60,"off_target")}
THRESHOLD=.02
LANES=("raw","finite_fill","raw_sidecar")


def normalize_depth(values, meters_per_unit=1.):
    """No-return normalization on axial depth, BEFORE making world points."""
    if not np.isfinite(meters_per_unit) or meters_per_unit<=0:
        raise ValueError("invalid depth scale")
    a=np.asarray(values,dtype=float)
    with np.errstate(over="ignore",invalid="ignore"):
        out=a*meters_per_unit
    return np.where(np.isfinite(out)&(out>0),out,np.nan)


def measured_validity(world, raw):
    """Unknown provenance is not equivalent to a finite image."""
    finite=np.isfinite(world).all(axis=-1)
    if raw is None:
        return None
    if raw.dtype!=np.bool_ or raw.shape!=finite.shape:
        raise ValueError("raw validity must be registered boolean image")
    return finite&raw


def provenance_guard(opt, center, views):
    """Each view has (world, raw validity or None, pos, mat, fov). Shadow only."""
    if len(views)!=2:
        raise ValueError("expected two registered views")
    validity=[]
    for world,raw,pos,mat,fov in views:
        measured=measured_validity(world,raw)
        if measured is None:
            return ("unknown_provenance",None),None
        validity.append((measured,pos,mat,fov))
    score=vis.visibility(center,validity)
    return vis.guard(opt,score,THRESHOLD),score


def tabletop_fill(world,mask,pos,mat,fov):
    """Perturbation on the original pixel rays at z=0. Never measured coverage."""
    h,w=mask.shape
    if world.shape!=(h,w,3):
        raise ValueError("mask/image mismatch")
    r,c=np.nonzero(mask)
    focal=h/(2*np.tan(np.deg2rad(fov/2)))
    ray=np.c_[(c-(w-1)/2)/focal,-(r-(h-1)/2)/focal,-np.ones(len(r))]@mat.T
    t=np.divide(-pos[2],ray[:,2],out=np.full(len(r),np.nan),where=np.abs(ray[:,2])>1e-12)
    good=np.isfinite(t)&(t>0)
    out=world.copy()
    out[mask]=np.nan
    out[r[good],c[good]]=pos+t[good,None]*ray[good]
    # Exact plane height avoids treating roundoff as physical height.
    out[r[good],c[good],2]=0.
    return out,int(good.sum())


def make_record(views,estimate,truth,target,side,lane):
    center=np.array([estimate.x_m,estimate.y_m])
    raw_opts=[];fill_opts=[];raw_views=[];filled_views=[];sidecar_views=[];audit=[]
    for i,(world,pos,mat,fov) in enumerate(views):
        p=holes.projected_center(target,pos,mat,fov)
        selected=holes.far_corner(p,side) if lane=="off_target" else p
        mask,bounds=holes.square_mask(selected,side) if side else (np.zeros(world.shape[:2],bool),None)
        # Synthetic camera no-return axial code: the source render itself is immutable.
        axial=-(world-pos)@mat[:,2]
        codes=axial.copy();codes[mask]=0.
        raw_valid=np.isfinite(normalize_depth(codes))&np.isfinite(world).all(axis=-1)
        raw=world.copy();raw[~raw_valid]=np.nan
        filled,filled_count=tabletop_fill(raw,mask,pos,mat,fov)
        fin_raw=np.isfinite(raw[...,2]);fin_fill=np.isfinite(filled[...,2])
        if not np.array_equal(raw_valid,fin_raw):
            raise RuntimeError("raw normalization parity failed")
        raw_opt=depth.one_view(raw,center,estimate.yaw_deg,pos,mat,fov)
        fill_opt=depth.one_view(filled,center,estimate.yaw_deg,pos,mat,fov)
        raw_opts.append(raw_opt);fill_opts.append(fill_opt)
        raw_views.append((fin_raw,pos,mat,fov));filled_views.append((fin_fill,pos,mat,fov))
        sidecar_views.append((filled,raw_valid,pos,mat,fov))
        boxpix=holes.visible_box(world,truth)
        audit.append(dict(camera=depth.CAMERA_NAMES[i],target_rc=p.tolist(),bounds=bounds,
            mask_pixels=int(mask.sum()),filled_pixels=filled_count,unreachable_pixels=int(mask.sum())-filled_count,
            total_pixels=int(mask.size),raw_invalid=int((~fin_raw).sum()),filled_invalid=int((~fin_fill).sum()),
            measured_invalid=int((~measured_validity(filled,raw_valid)).sum()),
            visible_box_pixels=int(boxpix.sum()),masked_box_pixels=int((mask&boxpix).sum()),
            source_sha=holes.digest(world),raw_world_sha=holes.digest(raw),filled_world_sha=holes.digest(filled),
            raw_valid_sha=holes.digest(raw_valid),filled_finite_sha=holes.digest(fin_fill),
            sidecar_valid_sha=holes.digest(measured_validity(filled,raw_valid)),
            raw_observation=holes.classify(raw_opt,truth),filled_observation=holes.classify(fill_opt,truth)))
    raw_opt=depth.fuse_obstacle(*raw_opts);filled_opt=depth.fuse_obstacle(*fill_opts)
    raw_score=vis.visibility(center,raw_views);filled_score=vis.visibility(center,filled_views)
    guarded,sidecar_score=provenance_guard(filled_opt,center,sidecar_views)
    absent,_=provenance_guard(filled_opt,center,[(world,None,pos,mat,fov) for world,_,pos,mat,fov in sidecar_views])
    record=dict(views=audit,
        raw=dict(fused=holes.classify(raw_opt,truth),guard=holes.classify(vis.guard(raw_opt,raw_score,THRESHOLD),truth),visibility=raw_score),
        finite_fill=dict(fused=holes.classify(filled_opt,truth),guard=holes.classify(vis.guard(filled_opt,filled_score,THRESHOLD),truth),visibility=filled_score),
        raw_sidecar=dict(fused=holes.classify(filled_opt,truth),guard=holes.classify(guarded,truth),visibility=sidecar_score),
        absent_provenance_status=absent[0])
    return raw_opt,record


def evaluate(item):
    original_grade=holes.grade_views
    modes={}
    def grade(views,estimate,truth,target):
        opt,clean=original_grade(views,estimate,truth,target)
        for name,(side,lane) in MASKS.items():
            _,modes[name]=make_record(views,estimate,truth,target,side,lane)
        m=modes["clean"]
        m["original_parity"]=(m["raw"]["fused"]==m["finite_fill"]["fused"]==clean["fused"]
            and all(v["raw_observation"]==v["filled_observation"]==c["observation"]
                    for v,c in zip(m["views"],clean["views"])))
        return opt,clean
    with patch.object(holes,"SIDES",()),patch.object(holes,"grade_views",grade):
        row=holes.evaluate(item)
    if not row["missing_cup"]:row["modes"]=modes
    return row


def summary(rows,split):
    wanted={(c.name,s) for c in swap.CASES for s in SEEDS[split]}
    if len(rows)!=len(wanted) or {(r["case"],r["seed"]) for r in rows}!=wanted:
        raise ValueError("incomplete cohort")
    integ=Counter()
    overall={m:Counter() for m in MASKS}
    by_case={c.name:{m:Counter() for m in MASKS} for c in swap.CASES}
    adverse=[]
    for row in rows:
        integ.update(assigned=1,missing_cup=row["missing_cup"],arm_steps=row["arm_steps"])
        if row["missing_cup"]:
            for mode in MASKS:
                overall[mode].update(assigned=1,missing_cup=1)
                by_case[row["case"]][mode].update(assigned=1,missing_cup=1)
            continue
        holes.check_modes(row["modes"],MASKS)
        clean=row["modes"]["clean"]
        integ.update(parity_fail=not(row["clean_parity"] and clean["original_parity"]),
            state_changed=not row["state_unchanged"],source_changed=not row["source_unchanged"])
        for mode,(size,lane) in MASKS.items():
            m=row["modes"][mode]
            raw,fill,side=(m[k] for k in LANES)
            clear=row["truth"] is None
            stat=Counter(assigned=1,box_scene=not clear,clear_scene=clear)
            for k in LANES:
                stat.update({"fused_"+k+"_"+m[k]["fused"]["label"]:1,
                             "guard_"+k+"_"+m[k]["guard"]["label"]:1})
            a,b,c=(m[k]["guard"]["label"] for k in LANES)
            stat.update(extra_false_empty=b=="false_empty" and a!="false_empty",
                blocked_false_empty=b=="false_empty" and c=="unknown",
                residual_false_empty=c=="false_empty",
                clear_target_refusal=clear and c=="unknown" and lane=="both",
                fill_changes_detector=raw["fused"]!=fill["fused"],
                hidden_blind=fill["visibility"]["both_invalid"]<raw["visibility"]["both_invalid"],
                new_underfit=fill["fused"]["label"]=="underfit" and clean["raw"]["fused"]["label"]!="underfit",
                control_changed=lane!="both" and any(m[k]["guard"]!=clean[k]["guard"] for k in LANES))
            integ.update(sidecar_count_mismatch=raw["visibility"]!=side["visibility"],
                filled_detector_mismatch=fill["fused"]!=side["fused"],
                missing_provenance_not_refused=m["absent_provenance_status"]!="unknown_provenance",
                no_joint=raw["visibility"]["joint_in_frame"]==0)
            for i,v in enumerate(m["views"]):
                integ.update(mask_area_mismatch=v["mask_pixels"]!=size*size,
                    raw_mask_mismatch=v["raw_valid_sha"]!=v["sidecar_valid_sha"],
                    source_hash_mismatch=v["source_sha"]!=clean["views"][i]["source_sha"],
                    unreachable=v["unreachable_pixels"],over_global=v["raw_invalid"]>.04*v["total_pixels"])
                if lane!="both":
                    integ.update(control_observation_changed=v["raw_observation"]!=clean["views"][i]["raw_observation"]
                        or v["filled_observation"]!=clean["views"][i]["filled_observation"])
            overall[mode].update(stat);by_case[row["case"]][mode].update(stat)
            if any(stat[k] for k in ("extra_false_empty","blocked_false_empty","residual_false_empty",
                    "new_underfit","control_changed")):
                adverse.append(dict(seed=row["seed"],case=row["case"],mode=mode,
                    raw=raw["guard"],finite_fill=fill["guard"],raw_sidecar=side["guard"],
                    raw_score=raw["visibility"]["score"],filled_score=fill["visibility"]["score"]))
    totals=Counter()
    for s in overall.values():totals.update(s)
    integrity_ok=not any(v for k,v in integ.items() if k!="assigned")
    gate=integrity_ok and not any(totals[k] for k in ("control_changed","new_underfit"))
    return dict(split=split,manifest=MASKS,lanes=LANES,threshold=THRESHOLD,integrity=integ,
                integrity_ok=bool(integrity_ok),gate=bool(gate),totals=totals,overall=overall,
                by_case=by_case,adverse=adverse)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--read",type=Path);p.add_argument("--dev-summary",type=Path);a=p.parse_args()
    if a.split=="holdout":
        d=json.loads(a.dev_summary.read_text()) if a.dev_summary else {}
        if d.get("split")!="dev" or not d.get("gate"):p.error("passing development integrity required")
    if a.read:
        rows=json.loads(gzip.decompress(a.read.read_bytes()) if a.read.suffix==".gz" else a.read.read_bytes())
    else:
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(evaluate,[(c,s) for s in SEEDS[a.split] for c in swap.CASES]))
    a.out.mkdir(parents=True,exist_ok=True)
    swap.base.write_json(a.out/"rows.json",rows)
    swap.base.write_json(a.out/"summary.json",summary(rows,a.split))


if __name__=="__main__":
    main()
