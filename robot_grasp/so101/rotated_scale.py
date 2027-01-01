"""Shadow-only rotated tabletop region calibration using physical contact replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import scale_region as r, square_calibration as sq

ROOT = Path("experiments/rotated_scale")
SEEDS = {"dev": range(9811000, 9811004), "holdout": range(9812000, 9812008)}
OBJECTS = {"dev": (("box", 38, 45), ("box", 50, 57), ("cylinder", 46, 52)),
           "holdout": (("box", 35, 42), ("box", 44, 51), ("box", 52, 59),
                       ("cylinder", 41, 49), ("cylinder", 49, 55))}
FACES = sq.FACES
TRANSVERSE = (-12, 0, 12)
AXIAL = tuple(range(13, 62, 2))
POSES = tuple(product((-7, 7), (-7, 7), (-20, 20)))
MODES = ("stale", "axis", "lines", "corners", "fault")
MARGIN = 3.
v = r.vision
codec = r.edge_independent


def jobs(split):
    return [(split, s, w, h, k, mass, 1.) for k in SEEDS[split]
            for s, w, h in OBJECTS[split] for mass in (135, 155)]


def positions():
    for axis, sign in FACES:
        for t in TRANSVERSE:
            for a in AXIAL:
                p = np.zeros(2)
                p[axis], p[1-axis] = sign*a, t
                yield p
    for sx, sy in sq.SIGNS:
        for x,y in product((20,28,36,44), repeat=2):
            yield np.array([sx*x,sy*y])


EDGE_READS = len(FACES)*len(TRANSVERSE)*len(AXIAL)
CORNER_READS = 64


def actual_gap(points, pose):
    """Evaluator only; signed margin in the rotated region's own frame, in mm."""
    dx,dy,angle = pose
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    local = (np.asarray(points)-[dx,dy]) @ rot
    return 36-np.max(np.abs(local),axis=-1)


def integrate(steps, pose, packet_size=10):
    values=[]
    for step in steps:
        data=np.asarray(step,dtype=float).reshape(-1,3)
        if not np.isfinite(data).all():
            raise ValueError("nonfinite contact")
        gap=actual_gap(1000*(data[:,:2]-v.CAM[:2]),pose)
        values.append(float(data[gap>=0,2].sum()))
    if not values or len(values)%packet_size:
        raise ValueError("incomplete contact packets")
    return np.asarray(values).reshape(-1,packet_size).mean(1).tolist()


def scan():
    m=mj.MjModel.from_xml_string(f"""<mujoco><visual><global offwidth="320" offheight="320"/></visual>
    <worldbody><geom name="desk" type="box" pos=".39 -.12 -.035" size=".49 .43 .035"/>
    <camera name="overhead" pos="{v.CAM[0]} {v.CAM[1]} {v.CAM[2]}" fovy="{v.FOV}"/>
    <body><freejoint/><geom type="sphere" size=".01" mass=".1"/></body></worldbody></mujoco>""")
    d=mj.MjData(m)
    rows=[]
    with mj.Renderer(m,height=v.PIXELS,width=v.PIXELS) as rr:
        rr.enable_depth_rendering()
        for p in positions():
            mj.mj_resetData(m,d)
            d.qpos[:3]=(*(np.asarray(v.CAM[:2])+p/1000),.011)
            mj.mj_step(m,d,nstep=250)
            loads=[]
            for _ in range(50):
                mj.mj_step(m,d)
                loads.append(r.sensor.desk_contacts(m,d,m.geom("desk").id))
            rr.update_scene(d,camera="overhead")
            depth=rr.render().astype("<f4",copy=True)
            rows.append(dict(center=sq.center(depth).tolist(),contacts=loads,frame=codec.encode(depth)))
    return rows


def measurements(probe, seed, pose):
    if len(probe)!=EDGE_READS+CORNER_READS:
        raise ValueError("incomplete probe")
    rng=np.random.default_rng([9810,seed])
    xy=np.array([x["center"] for x in probe])
    loads=np.array([np.mean(integrate(x["contacts"],pose)) for x in probe])
    return xy+rng.uniform(-.5,.5,xy.shape), loads+rng.normal(0,2,len(probe))


def crossing(x,y):
    """Bracket a single step with valid high/low plateaus, never use the true edge."""
    if not np.isfinite([x,y]).all() or np.any(np.diff(x)<=0):
        return None
    k=int(np.sum(y>80))
    if not 0<k<len(y) or not (y[:k]>80).all() or not (y[k:]<20).all() or x[k]-x[k-1]>4:
        return None
    return float((x[k]+x[k-1])/2)


def fit(xy,loads,axis_only=False):
    if xy.shape!=(EDGE_READS+CORNER_READS,2) or loads.shape!=(len(xy),):
        return None
    if not np.isfinite(xy).all() or not np.isfinite(loads).all():
        return None
    planes=[]
    for f,(axis,sign) in enumerate(FACES):
        samples=[]
        for j in range(3):
            ids=slice((3*f+j)*len(AXIAL),(3*f+j+1)*len(AXIAL))
            a=crossing(sign*xy[ids,axis],loads[ids])
            if a is None:
                return None
            samples.append([float(np.mean(xy[ids,1-axis])),a])
        t,a=np.array(samples).T
        if axis_only:
            slope, intercept=0.,float(a[1])
        else:
            slope,intercept=np.linalg.lstsq(np.column_stack((t,np.ones(3))),a,rcond=None)[0]
            if np.max(np.abs(a-slope*t-intercept))>1.5 or abs(slope)>.55:
                return None
        normal=np.zeros(2)
        normal[axis],normal[1-axis]=sign,-slope
        norm=np.linalg.norm(normal)
        planes.append([*(normal/norm),intercept/norm])
    z=np.array(planes)
    # A known square must have nearly opposite and orthogonal edges and plausible width.
    if not axis_only:
        if (abs(z[0,:2]@z[1,:2]+1)>.025 or abs(z[2,:2]@z[3,:2]+1)>.025
                or abs(z[0,:2]@z[2,:2])>.12
                or any(not 67<=z[a,2]+z[b,2]<=77 for a,b in ((0,1),(2,3)))):
            return None
    return z.tolist()


def fitted_gap(xy,planes):
    z=np.asarray(planes)
    return np.min(z[:,2]-np.asarray(xy) @ z[:,:2].T,axis=-1)


def verify_corners(xy,loads,planes):
    if planes is None:
        return None
    y=loads[EDGE_READS:]
    if len(y)!=CORNER_READS or not np.isfinite(y).all() or np.any((y>=20)&(y<=80)):
        return None
    gap=fitted_gap(xy[EDGE_READS:],planes)
    clear=np.abs(gap)>MARGIN
    if not np.any(clear & (gap>0)) or not np.any(clear & (gap<0)):
        return None
    if np.any(clear & ((gap>0)!=(y>80))):
        return None
    return planes


def device(probe,seed,pose):
    xy,w=measurements(probe,seed,pose)
    axis=fit(xy,w,True)
    lines=fit(xy,w)
    corners=verify_corners(xy,w,lines)
    failed=w.copy()
    # Independent corner probe lost/ambiguous: do not silently drop it.
    failed[EDGE_READS]=50.
    return dict(axis=axis,lines=lines,corners=corners,fault=verify_corners(xy,failed,lines))


def footprint(depth):
    if v.propose(depth)["status"]!="proposed":
        return None
    roi=depth[v.ROI:-v.ROI,v.ROI:-v.ROI]
    y,x=np.nonzero(v.CAM[2]-roi>.005)
    return 1000*(v.world_xy(x,y,roi[y,x].astype(float))-v.CAM[:2])


def evaluate(row,devices):
    points=footprint(codec.decode(row["depth"]))
    if codec.sha(codec.decode(row["depth"]))!=row["frames"][0]:
        raise ValueError("depth record mismatch")
    if row.get("gate")!="admitted":
        raise ValueError("unexpected rejected trajectory")
    if (len(row["contacts"])!=row["plan"]["approach"]
            or r.sensor.region_trace(row["contacts"])!=(row["scale"],row["full"])
            or not np.allclose(row["drive100"],.95,atol=1e-9,rtol=0)):
        raise ValueError("record or action drift")
    results=[]
    for pose,dev in zip(POSES,devices,strict=True):
        scale=integrate(row["contacts"],pose)
        estimate=r.table_scale.decide(*r.table_scale.sample(dict(args=row["args"],scale=scale),"stress"),
                                      row["plan"]["approach"])
        result=dict(pose=pose,raw=estimate,excluded_g=float(np.median(np.subtract(row["full"],scale)[20:70])))
        for mode in MODES:
            if points is None:
                gap=None
            elif mode=="stale":
                gap=float(np.min(36-np.max(np.abs(points),axis=1)))
            else:
                gap=None if dev[mode] is None else float(np.min(fitted_gap(points,dev[mode])))
            result[mode]=estimate["light"] if gap is not None and gap>=MARGIN else None
        results.append(result)
    return dict(args=row["args"],poses=results)


def summarize(cases,mode):
    by_pose=[]
    for i,pose in enumerate(POSES):
        records=[(c["args"][-2],c["poses"][i]) for c in cases]
        counts=r.table_scale.counts([(m,x[mode]) for m,x in records])
        counts["leaked_partial"]=sum(x[mode] is True and x["excluded_g"]>5 for _,x in records)
        by_pose.append(dict(pose=pose,**counts))
    totals={k:sum(z[k] for z in by_pose) for k in ("light","heavy_as_light","missing","leaked_partial")}
    return dict(**totals,by_pose=by_pose)


def analyze(rows,probe,split):
    if [tuple(x["args"]) for x in rows]!=jobs(split):
        raise ValueError("wrong cohort")
    if any(sq.center(codec.decode(x["frame"])).tolist()!=x["center"] for x in probe):
        raise ValueError("probe center mismatch")
    devices={str(seed):[device(probe,seed,pose) for pose in POSES] for seed in SEEDS[split]}
    cases=[evaluate(x,devices[str(x["args"][4])]) for x in rows]
    counts={m:summarize(cases,m) for m in MODES}
    failure={m:sum(z[m] is None for ds in devices.values() for z in ds)
             for m in ("axis","lines","corners","fault")}
    physics={k:sum(bool(row["outcome"].get(k)) for row in rows)
             for k in ("strict","collision","high","released","alarm")}
    n=len(rows)
    z=counts["corners"]
    passed=(physics["strict"]==n and physics["collision"]==0 and physics["high"]==0
            and z["heavy_as_light"]==0 and z["leaked_partial"]==0
            and z["light"]>=n*len(POSES)/8 and counts["fault"]["missing"]==n*len(POSES))
    shape={}
    for s,w,h in OBJECTS[split]:
        g=[c for c in cases if tuple(c["args"][1:4])==(s,w,h)]
        shape[f"{s}_{w}x{h}"]={m:{k:v for k,v in summarize(g,m).items() if k!="by_pose"} for m in MODES}
    return dict(physics=physics,passed=passed,counts=counts,calibration_failures=failure,
                read_cost={"stale":0,"axis":EDGE_READS,"lines":EDGE_READS,"corners":EDGE_READS+CORNER_READS},
                by_shape=shape,devices=devices,cases=cases)


def manifest(root):
    files=[Path(__file__),root/"PROTOCOL.md",root/"probe.xz",root/"smoke.json",
           *sorted((root/"dev").glob("*.xz")),root/"dev/summary.json"]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def check_dev(root):
    if not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    if manifest(root)!=json.loads((root/"frozen.json").read_bytes()):
        raise ValueError("frozen dev changed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("smoke","collect","verify"))
    parser.add_argument("--split",choices=tuple(SEEDS),default="dev")
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--workers",type=int,default=4)
    opt=parser.parse_args()
    root,split=opt.root,opt.split
    if opt.action=="smoke":
        row=r.sensor.simulate(("dev","box",38,45,9819000,135,1.),parity=True)
        r.write_json(root/"smoke.json",r.smoke_record(row))
        with (root/"probe.xz").open("xb") as f:
            f.write(lzma.compress(json.dumps(scan(),allow_nan=False,separators=(",",":")).encode(),preset=3))
        print("control parity",row["parity"],"probe reads",EDGE_READS+CORNER_READS)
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
    probe=json.loads(lzma.decompress((root/"probe.xz").read_bytes()))
    result=analyze(rows,probe,split)
    # JSON round-trip avoids tuple/list differences.
    result=json.loads(json.dumps(result,allow_nan=False))
    if opt.action=="verify":
        if result!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        r.write_json(out/"summary.json",result)
        if split=="dev" and result["passed"]:
            r.write_json(root/"frozen.json",manifest(root))
    print(split,result["physics"],result["calibration_failures"],result["passed"],
          {m:{k:v for k,v in z.items() if k!="by_pose"} for m,z in result["counts"].items()})


if __name__=="__main__":
    main()
