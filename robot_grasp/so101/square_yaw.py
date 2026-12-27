"""Depth-only unresolved PCA contour orientation, paired with the original route."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots import single_shape as s
from robot_grasp.so101 import boost_deadline as b

p = b.p
vision = p.pick.vision
DIMS = {"dev": ((37,37,33),(49,49,51)),
        "holdout": ((32,32,29),(38,38,35),(42,42,41),(48,48,49),(54,54,57))}
SEEDS = {"dev": range(6121000,6121004), "holdout": range(6120100,6120112)}
SHAPES = s.SHAPES
PHYSICS = s.PHYSICS
MODES = ("pca", "contour")
AREA_RATIO = .92


def ordered_axes(yaw, first=0.):
    # Square edge conventions differ by 90 degrees; canonicalize the pair.
    angles = [vision.axial(round(vision.axial(yaw+a),10)) for a in (0.,90.)]
    return sorted(angles, key=lambda a:(round(vision.heading_error(a,first),10),a))


def hull(xy):
    """Monotone chain on unique XY vertices; exclude collinear interior points."""
    pts = sorted(set(map(tuple, np.asarray(xy,float))))
    if len(pts)<3:
        return np.asarray(pts)
    def cross(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def chain(seq):
        out=[]
        for q in seq:
            while len(out)>=2 and cross(out[-2],out[-1],q)<=0.:
                out.pop()
            out.append(q)
        return out
    return np.asarray(chain(pts)[:-1]+chain(reversed(pts))[:-1])


def minimum_rectangle(xy):
    vertices = hull(xy)
    if len(vertices)<3:
        return None
    e = np.roll(vertices,-1,axis=0)-vertices
    # Each hull edge defines a possible minimum rectangle; keep both axes.
    headings = np.degrees(np.arctan2(e[:,1],e[:,0]))
    options=[]
    for a in headings:
        yaw = ordered_axes(a)[0]
        r = np.deg2rad(yaw)
        x = np.array([np.cos(r),np.sin(r)])
        y = np.array([-x[1],x[0]])
        area = float(np.ptp(vertices@x)*np.ptp(vertices@y))
        options.append((area,yaw))
    min_area=min(a for a,_ in options)
    # Numerically equal areas choose the same heading irrespective of hull order.
    _,yaw=min((v for v in options if v[0]<=min_area+1e-14),
              key=lambda v:(round(abs(v[1]),10),v[1]))
    return dict(area_m2=min_area, yaw_deg=yaw, hull_vertices=len(vertices))


def contour_plan(depth, original):
    """Use only depth and original vision output. Unchanged branch returns it verbatim."""
    info = dict(triggered=False, reason=original["status"], area_ratio=None, rectangle=None)
    if original["status"]!="proposed":
        return original,info
    if original["heading_resolved"]:
        info["reason"]="pca_resolved"
        return original,info
    roi = np.asarray(depth)[vision.ROI:-vision.ROI,vision.ROI:-vision.ROI]
    v,u=np.nonzero(vision.CAM[2]-roi>.005)
    xy=vision.world_xy(u,v,roi[v,u].astype(float))
    rectangle=minimum_rectangle(xy)
    area=float(np.prod(np.ptp(xy,axis=0)))
    if rectangle is None or area<=0:
        info["reason"]="degenerate"
        return original,info
    ratio=rectangle["area_m2"]/area
    info.update(area_ratio=ratio,rectangle=rectangle)
    if ratio>=AREA_RATIO:
        info["reason"]="area_veto"
        return original,info
    yaw=ordered_axes(rectangle["yaw_deg"],original["plans"]["oriented"][0]["yaw_deg"])
    candidates=[vision.candidate(xy,np.asarray(original["center_m"]),original["top_m"],a) for a in yaw]
    info.update(triggered=True,reason="contour")
    return dict(original,plans=dict(original["plans"],oriented=candidates)),info


def selected(o):
    return next(((i,c) for i,c in enumerate(o["plans"].get("oriented",[])) if c["width_pass"]),(None,None))


def block(job):
    split,i,j,shape,out=job
    item=vision.Fixture(f"{split}_{i}",shape,DIMS[split][i])
    m=vision.scene(item)
    p.pick.physics(m,m.geom("desk").id,m.geom("shape").id)
    d=mj.MjData(m)
    trials={mode:b.Trial("so101",item) for mode in MODES}
    rows=[]
    with mj.Renderer(m,height=vision.PIXELS,width=vision.PIXELS) as renderer:
        for seed in SEEDS[split][j:j+2]:
            obs,depth=p.pick.observed_fixture(item,seed,m,d,renderer,return_depth=True)
            assert obs["observation"]==vision.propose(depth)
            original=obs["observation"]
            improved,info=contour_plan(depth,original)
            obs=dict(obs,shape=shape)
            lanes={}
            for mode,o in zip(MODES,(original,improved)):
                index,c=selected(o)
                inp=dict(obs,observation=o,candidate=c)
                lanes[mode]=dict(observation=o,selected_index=index,candidate=c,
                    arm=p.run_arm(trials[mode],inp,physics=PHYSICS,grips=("boost100",)))
            assert lanes["pca"]["candidate"]==obs["candidate"]
            rows.append(dict(input=obs,depth_b64=base64.b64encode(depth.tobytes()).decode(),
                             fit=info,lanes=lanes))
    raw=json.dumps(rows,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    (out/f"{item.key}-{j:02}.json.gz").write_bytes(gzip.compress(raw,mtime=0))
    print(split,shape,i,j,"complete",flush=True)


def collect(split,out,workers):
    jobs=[]
    for shape in SHAPES:
        (out/shape).mkdir(exist_ok=True,parents=True)
        jobs.extend((split,i,j,shape,out/shape) for i in range(len(DIMS[split]))
                    for j in range(0,len(SEEDS[split]),2))
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def matches_archive(actual,saved):
    """Allow only last-bit differences in non-decision diagnostics across BLAS builds."""
    if not isinstance(saved,dict) or actual.keys()!=saved.keys():
        return False
    for key,value in actual.items():
        other=saved[key]
        if key in ("anisotropy","area_ratio","area_m2") and value is not None:
            if not isinstance(other,float) or not np.isclose(value,other,atol=1e-14,rtol=0):
                return False
        elif key=="rectangle" and isinstance(value,dict):
            if not matches_archive(value,other):
                return False
        elif value!=other:
            return False
    return True


def load_and_validate(folder,split,shape):
    rows=p.cal.load(folder/shape)
    expected={(f"{split}_{i}",seed):dims for i,dims in enumerate(DIMS[split]) for seed in SEEDS[split]}
    for mode in MODES:
        paired=[dict(input=r["input"],arms={"so101":r["lanes"][mode]["arm"]}) for r in rows]
        p.validate_pairs(paired,expected,arms=("so101",),physics=PHYSICS,grips=(.60,),shape=shape)
    for r in rows:
        inp=r["input"]
        raw=base64.b64decode(r["depth_b64"],validate=True)
        assert hashlib.sha256(raw).hexdigest()==inp["depth_sha256"]
        depth=np.frombuffer(raw,dtype="<f4").reshape(vision.PIXELS,vision.PIXELS)
        o=vision.propose(depth)
        new,info=contour_plan(depth,o)
        if not (matches_archive(o,inp["observation"]) and matches_archive(info,r["fit"])
                and inp["shape"]==shape and selected(o)[1]==inp["candidate"]):
            raise ValueError("depth replay differs from recorded observation")
        for mode,observation in zip(MODES,(o,new)):
            lane=r["lanes"][mode]
            if not matches_archive(observation,lane["observation"]):
                raise ValueError("lane observation mismatch")
            assert selected(observation)==(lane["selected_index"],lane["candidate"])
            for runs in lane["arm"]["values"].values():
                run,=runs
                assert (run["mode"],run["switch"],run["high_steps"])==("boost100",50,1850)
                assert not run["decision"] and len(run["samples"])==9
                assert abs(sum(run["stage_normal_Ns"].values())-run["normal_Ns"])<1e-8
        a,c=(r["lanes"][mode] for mode in MODES)
        if not info["triggered"]:
            assert a==c,("veto changed executed trajectory",shape,inp["identity"],inp["seed"])
        for k in PHYSICS:
            u,v=[r["lanes"][mode]["arm"]["values"].get(k) for mode in MODES]
            if u and v:
                assert u[0]["initial"]==v[0]["initial"]
    return rows


def heading_error_square(inp,a):
    # Settled orientation for evaluator only, independent of policy inputs.
    w,x,y,z=inp["qpos"][3:7]
    yaw=np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    return float(abs((a-yaw+45)%90-45))


def summarize_rows(rows,split,shape):
    totals={mode:Counter() for mode in MODES}
    stages={mode:Counter() for mode in MODES}
    by_size={str(x[0]):{mode:Counter() for mode in MODES} for x in DIMS[split]}
    paired=Counter()
    by_seed={seed:[0,0] for seed in SEEDS[split]}
    angles={mode:[] for mode in MODES}
    requests={mode:[] for mode in MODES}
    trigger=Counter()
    cases=[]
    for r in rows:
        inp=r["input"]; size=str(inp["dimensions_mm"][0])
        lanes=r["lanes"]
        trigger[r["fit"]["reason"]]+=1
        for mode,lane in lanes.items():
            stages[mode][lane["arm"]["status"]]+=1
            if lane["candidate"] is not None and shape=="box":
                angles[mode].append(heading_error_square(inp,lane["candidate"]["yaw_deg"]))
            for c in lane["observation"]["plans"].get("oriented",[]):
                requests[mode].append(c["requested_open_m"])
        for key in PHYSICS:
            flags={}
            for mode,lane in lanes.items():
                run=lane["arm"]["values"].get(key,[None])[0]
                f=p.flags(run)
                totals[mode].update({k:int(v) for k,v in f.items()})
                by_size[size][mode].update({k:int(v) for k,v in f.items()})
                flags[mode]=f
            a,c=(flags[m] for m in MODES)
            for k in a:
                paired[k+"_new"]+=int(c[k] and not a[k])
                paired[k+"_removed"]+=int(a[k] and not c[k])
            by_seed[inp["seed"]][0]+=int(c["strict"])-int(a["strict"])
            by_seed[inp["seed"]][1]+=1
            if a!=c:
                cases.append(dict(identity=inp["identity"],seed=inp["seed"],physics=key,pca=a,contour=c))
    n=len(rows)*len(PHYSICS)
    seed=np.array(list(by_seed.values()))
    delta=seed[:,0]/seed[:,1]
    idx=np.random.default_rng(6121).integers(len(seed),size=(10000,len(seed)))
    bounds=np.quantile(delta[idx].mean(axis=1),[.025,.975]).tolist()
    return dict(scenes=len(rows),assignments=n,executions=2*n-sum(t["reject"] for t in totals.values()),
                actual_runs={m:n-t["reject"] for m,t in totals.items()}, stages=stages,
                flags=totals,by_size=by_size,paired=paired,changed_cases=cases,
                contour_reasons=trigger,strict_delta=(totals["contour"]["strict"]-totals["pca"]["strict"])/n,
                strict_delta_seed_interval=bounds,selected_heading_error_deg={
                    m:dict(n=len(a),median=float(np.median(a)) if a else None,max=max(a,default=None))
                    for m,a in angles.items()})


def summarize(folder,split):
    return {shape:summarize_rows(load_and_validate(folder,split,shape),split,shape) for shape in SHAPES}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=DIMS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--collect",action="store_true")
    group.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=7)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.collect:
        collect(args.split,args.out,args.workers)
    out=summarize(args.read or args.out,args.split)
    (args.out/"summary.json").write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
