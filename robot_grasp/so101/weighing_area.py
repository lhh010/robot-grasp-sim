"""Shadow-only tabletop sensing-area sizing and calibrated-pose envelope audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import scale_region as r

ROOT = Path("experiments/weighing_area")
SEEDS = {"dev": range(9831000, 9831004), "holdout": range(9832000, 9832006)}
OBJECTS = {"dev": (("box",39,46),("box",50,55),("cylinder",47,53)),
           "holdout": (("box",35,43),("box",45,52),("box",54,60),
                       ("cylinder",42,50),("cylinder",50,58))}
SIZES=(72,88,104)
POSES=tuple(product((-8,8),(-10,10),(-27,-18,18,27)))
MARGIN=3.
XY_ERR=1.
ANGLE_ERR=1.5
STRAY_POINT=(45.,0.)
STRAY_G=20.
MODES=("point","bound","hidden_bad","invalid","stray")
v=r.vision
codec=r.edge_independent


def jobs(split):
    return [(split,s,w,h,k,m,1.) for k in SEEDS[split] for s,w,h in OBJECTS[split] for m in (135,155)]


def local(points,pose):
    x,y,a=pose
    a=np.deg2rad(a)
    rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return (np.asarray(points)-[x,y]) @ rot


def gap(points,pose,size):
    return size/2-np.max(np.abs(local(points,pose)),axis=-1)


def guaranteed_gap(points,observed,size,xy_error=XY_ERR,angle_error=ANGLE_ERR):
    """Conservative local-axis clearance, using observed pose and certified bounds only.

    ||Rtrue'*(p-ctrue)-Robs'*(p-cobs)||2 <= sqrt(2)*xy_error
      + 2*sin(angle_error/2)*||p-cobs||2. L_inf <= L2.
    """
    points=np.asarray(points,dtype=float)
    pose=np.asarray(observed,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=2 or len(points)==0 or pose.shape!=(3,)
            or not np.isfinite(points).all() or not np.isfinite(pose).all()
            or not np.isfinite([size,xy_error,angle_error]).all()
            or size<=0 or xy_error<0 or not 0<=angle_error<=180):
        return None
    uncertainty=np.sqrt(2)*xy_error+2*np.sin(np.deg2rad(angle_error)/2)*np.linalg.norm(points-pose[:2],axis=1)
    return float(np.min(gap(points,pose,size)-uncertainty))


def vote(light,points,observed,size,*,calibration_valid=True,bounded=True):
    if not calibration_valid or points is None or light is None:
        return None
    clearance=guaranteed_gap(points,observed,size,XY_ERR if bounded else 0.,ANGLE_ERR if bounded else 0.)
    return light if clearance is not None and clearance>=MARGIN else None


def footprint(depth):
    if v.propose(depth)["status"]!="proposed":
        return None
    roi=depth[v.ROI:-v.ROI,v.ROI:-v.ROI]
    y,x=np.nonzero(v.CAM[2]-roi>.005)
    if not len(x):
        return None
    return 1000*(v.world_xy(x,y,roi[y,x].astype(float))-v.CAM[:2])


def pack(contacts):
    if not contacts or len(contacts)%10:
        raise ValueError("incomplete packets")
    lengths=np.array([len(step) for step in contacts])
    data=np.asarray([row for step in contacts for row in step],dtype=float).reshape(-1,3)
    if not np.isfinite(data).all():
        raise ValueError("invalid contacts")
    indices=np.repeat(np.arange(len(contacts)),lengths)
    return data,indices,len(contacts)


def integrate(packed,pose,size):
    data,indices,n=packed
    mask=gap(1000*(data[:,:2]-v.CAM[:2]),pose,size)>=0
    perstep=np.bincount(indices[mask],weights=data[mask,2],minlength=n)
    return perstep.reshape(-1,10).mean(1).tolist()


def device(seed,pose):
    # Virtual external calibration certificate; not inferred from real measurements.
    # One shared measured pose per case/size/mask. Truth used here only to generate observations.
    idx=POSES.index(pose)
    rng=np.random.default_rng([9830,seed,idx])
    delta=rng.uniform([-XY_ERR,-XY_ERR,-ANGLE_ERR],[XY_ERR,XY_ERR,ANGLE_ERR])
    wrong=np.array([-8*np.sign(pose[0]),-8*np.sign(pose[1]),-6*np.sign(pose[2])])
    return (np.asarray(pose)+delta).tolist(),(np.asarray(pose)+wrong).tolist()


def evaluate(row):
    depth=codec.decode(row["depth"])
    if codec.sha(depth)!=row["frames"][0]:
        raise ValueError("depth mismatch")
    admitted=row.get("gate")=="admitted"
    points=footprint(depth)
    out=[]
    if admitted:
        if (len(row["contacts"])!=row["plan"]["approach"] or
                r.sensor.region_trace(row["contacts"])!=(row["scale"],row["full"])
                or not np.allclose(row["drive100"],.95,atol=1e-9,rtol=0)):
            raise ValueError("record or fixed drive mismatch")
        packed=pack(row["contacts"])
        if not np.allclose(integrate(packed,(0,0,0),72),row["scale"],rtol=0,atol=1e-9):
            raise ValueError("axis-aligned parity mismatch")
    for pose in POSES:
        observed,wrong=device(row["args"][4],pose)
        record=dict(pose=pose,observed=observed,wrong=wrong,sizes={})
        for size in SIZES:
            margin=None if points is None else float(np.min(gap(points,pose,size)))
            stray=bool(gap(np.array(STRAY_POINT),pose,size)>=0)
            if admitted:
                scale=integrate(packed,pose,size)
                excluded=float(np.median(np.subtract(row["full"],scale)[20:70]))
                estimate=r.table_scale.decide(*r.table_scale.sample(dict(args=row["args"],scale=scale),"stress"),
                                              row["plan"]["approach"])
                noisy=[value+(STRAY_G if stray else 0.) for value in scale]
                extra=r.table_scale.decide(*r.table_scale.sample(dict(args=row["args"],scale=noisy),"stress"),
                                           row["plan"]["approach"])
                light=estimate["light"]
            else:
                estimate=extra={"light":None}
                excluded=None
                light=None
            result=dict(raw=estimate,extra=extra,oracle_margin=margin,excluded_g=excluded,stray_in_mask=stray)
            result.update(point=vote(light,points,observed,size,bounded=False),
                          bound=vote(light,points,observed,size),
                          hidden_bad=vote(light,points,wrong,size),
                          invalid=vote(light,points,wrong,size,calibration_valid=False),
                          stray=vote(extra["light"],points,observed,size))
            record["sizes"][str(size)]=result
        out.append(record)
    return dict(args=row["args"],poses=out,admitted=admitted)


def counts(cases,size,mode):
    records=[(c["args"][-2],p["sizes"][str(size)]) for c in cases for p in c["poses"]]
    result=r.table_scale.counts([(m,z[mode]) for m,z in records])
    result["partial_light"]=sum(z[mode] is True and z["excluded_g"] is not None and z["excluded_g"]>5 for _,z in records)
    result["outside_light"]=sum(z[mode] is True and (z["oracle_margin"] is None or z["oracle_margin"]<MARGIN) for _,z in records)
    result["stray_in_mask"]=sum(z["stray_in_mask"] for _,z in records)
    return result


def coverage(cases,size):
    result=dict(outside=0,inside_load_not_light=0,inside_bound_abstain=0,inside_bound_light=0)
    for c in cases:
        if c["args"][-2]!=135:
            continue
        for p in c["poses"]:
            z=p["sizes"][str(size)]
            if z["oracle_margin"] is None or z["oracle_margin"]<MARGIN:
                result["outside"]+=1
            elif z["raw"]["light"] is not True:
                result["inside_load_not_light"]+=1
            elif z["bound"] is not True:
                result["inside_bound_abstain"]+=1
            else:
                result["inside_bound_light"]+=1
    return result


def analyze(rows,split):
    if [tuple(x["args"]) for x in rows]!=jobs(split):
        raise ValueError("cohort mismatch")
    cases=[evaluate(row) for row in rows]
    totals={str(size):{m:counts(cases,size,m) for m in MODES} for size in SIZES}
    physics={k:sum(bool(x.get("outcome",{}).get(k)) for x in rows)
             for k in ("strict","collision","high","released","alarm")}
    groups={}
    for s,w,h in OBJECTS[split]:
        g=[c for c in cases if tuple(c["args"][1:4])==(s,w,h)]
        groups[f"{s}_{w}x{h}"]={str(size):coverage(g,size) for size in SIZES}
    by_pose={}
    for i,pose in enumerate(POSES):
        g=[dict(args=c["args"],poses=[c["poses"][i]]) for c in cases]
        by_pose[str(i)]=dict(pose=pose,counts={str(size):{m:counts(g,size,m) for m in MODES} for size in SIZES})
    n=len(rows)*len(POSES)
    passed=(physics["strict"]==len(rows) and physics["collision"]==0 and physics["high"]==0
            and all(totals[str(size)][m][k]==0 for size in SIZES for m in ("bound","stray")
                    for k in ("heavy_as_light","outside_light","partial_light"))
            and all(totals[str(size)]["invalid"]["missing"]==n for size in SIZES)
            and totals["104"]["bound"]["light"]-totals["72"]["bound"]["light"]>=n*.05)
    return dict(physics=physics,passed=passed,totals=totals,by_shape=groups,by_pose=by_pose,
                coverage={str(size):coverage(cases,size) for size in SIZES},cases=cases)


def manifest(root):
    files=[Path(__file__),root/"PROTOCOL.md",root/"smoke.json",*sorted((root/"dev").glob("*.xz")),root/"dev/summary.json"]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def check_dev(root):
    if not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    if manifest(root)!=json.loads((root/"frozen.json").read_bytes()):
        raise ValueError("frozen input drift")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("smoke","collect","verify"))
    p.add_argument("--split",choices=tuple(SEEDS),default="dev")
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--workers",type=int,default=4)
    opt=p.parse_args();root,split=opt.root,opt.split
    if opt.action=="smoke":
        row=r.sensor.simulate(("dev","box",39,46,9839000,135,1.),parity=True)
        r.write_json(root/"smoke.json",r.smoke_record(row))
        print("control parity",row["parity"])
        return
    if split=="holdout":
        check_dev(root)
    out=root/split
    if opt.action=="collect":
        out.mkdir(exist_ok=False)
        cohort=jobs(split)
        tasks=[(out/f"{i:03}.xz",cohort[i:i+2]) for i in range(0,len(cohort),2)]
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(r.collect_pair,tasks))
    rows=[x for p in sorted(out.glob("[0-9]*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    result=json.loads(json.dumps(analyze(rows,split),allow_nan=False))
    if opt.action=="verify":
        if result!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        r.write_json(out/"summary.json",result)
        if split=="dev" and result["passed"]:
            r.write_json(root/"frozen.json",manifest(root))
    print(split,result["physics"],result["passed"],result["totals"],result["coverage"])


if __name__=="__main__":
    main()
