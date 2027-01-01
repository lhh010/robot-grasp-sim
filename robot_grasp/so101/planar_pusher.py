"""Paired tabletop sphere, planar pusher and vision-limited stroke audit. Adapted from alpha.93 (9197bc81)."""
import argparse
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import relative_motion as a
from robot_grasp.so101 import motion_budget as budget

e,q,s,g,v,r,t=a.e,a.q,a.s,a.g,a.v,a.r,a.t
ROOT=Path("experiments/planar_pusher")
SEEDS={"dev":range(9941000,9941002),"holdout":range(9942000,9942004)}
ITEMS={"dev":(("box",37,46),("cylinder",43,52)),
       "holdout":(("box",35,44),("box",46,55),("cylinder",40,48))}
SCENES=("gap","press")
ARMS=("sphere","plane","limited")
OFFSETS=(-4,0,4)
MODES=("grid","moment","budget","bounded")
VIS_ERR=.5
COP_ERR=.5
COM_RADIUS=4.
MIN_MOVE=40.


def jobs(split):
    return [(split,shape,w,h,seed,m,scene,n,offset,arm) for seed in SEEDS[split]
            for shape,w,h in ITEMS[split] for scene in SCENES for m,n in q.PAIRS[:2]
            for offset in OFFSETS for arm in ARMS]


def bench(job):
    args,n,offset,arm=job[:-3],job[-3],job[-2],job[-1]
    _,shape,width,h,k,mass,scene=args
    rng=np.random.default_rng([994,k,width,h])
    xy=np.asarray(v.CAM[:2])+rng.uniform(-.003,.003,2)
    yaw=rng.uniform(-15,15)
    direction=g.rotation(yaw)[:,0]
    tangent=np.array([-direction[1],direction[0]])
    neighbor=xy+direction*(width/2+(18. if scene=="gap" else 8.2))/1000
    park=neighbor-.13*tangent
    dims=[width,width,h] if shape=="box" else [width,h]
    size=" ".join(str(d/2000) for d in dims)
    base,_=e.eccentric_bench(args,offset)
    inertia=" ".join(str(x) for x in base.body_inertia[base.geom_bodyid[base.geom("target").id]])
    inertial=(f'<inertial pos="{offset/1000} 0 0" mass="{mass/1000}" diaginertia="{inertia}"/>' if offset else "")
    geom = ('type="sphere" size=".004"' if arm=="sphere" else
            'type="box" size=".006 .004 .004"')
    model=mj.MjModel.from_xml_string(f"""<mujoco>
    <visual><global offwidth="320" offheight="320"/></visual>
    <worldbody><geom name="desk" type="box" pos=".39 -.12 -.035" size=".49 .43 .035" friction=".3"/>
    <camera name="overhead" pos="{v.CAM[0]} {v.CAM[1]} {v.CAM[2]}" fovy="{v.FOV}"/>
    <body name="target_body" pos="{xy[0]} {xy[1]} {h/2000+.002}" euler="0 0 {yaw}"><freejoint/>
    {inertial}<geom name="target" type="{shape}" size="{size}" mass="{mass/1000}" friction="1"/></body>
    <body name="neighbor" pos="{neighbor[0]} {neighbor[1]} .010" euler="0 0 {yaw}"><freejoint/>
    <geom name="other" type="box" size=".008 .008 .008" mass="{n/1000}" friction=".2"/></body>
    <body name="pusher_body" mocap="true" pos="{park[0]} {park[1]} .08" euler="0 0 {yaw}">
    <geom name="pusher" {geom} friction=".25" rgba=".6 .6 .6 1"/></body></worldbody>
    </mujoco>""")
    return model,direction,tangent,neighbor,park


def pusher_contact(m,d,pusher,target,neighbor):
    out=[0.,0.,0.]
    force=np.empty(6)
    for i,c in enumerate(d.contact):
        if c.efc_address<0 or pusher not in c.geom:
            continue
        mj.mj_contactForce(m,d,i,force)
        key=0 if neighbor in c.geom else 1 if target in c.geom else 2
        out[key]+=max(0.,float(force[0]))
    return out


def motion_state(d):
    return dict(qpos=d.qpos[:14].tolist(),qvel=d.qvel[:12].tolist())


def measure(m,d,ids,pusher):
    records=[];pairs=[];push=[];vel=[]
    start=motion_state(d)
    for _ in range(800):
        mj.mj_step(m,d)
        desk,pair=t.sample(m,d,*ids)
        # Table reactions must originate only from the two physical items.
        records.append(desk);pairs.append(pair)
        push.append(pusher_contact(m,d,pusher,ids[1],ids[2]))
        vel.append(float(np.max(np.linalg.norm(d.qvel[:12].reshape(4,3)[::2],axis=1))))
    depth=q.d.snapshot(m,d)
    return dict(depth=depth,contacts=records,pair=pairs,pusher=push,velocity=vel,
                start=start,end=motion_state(d),external=d.xfrc_applied.tolist())


def segment(m,d,mocap,end,n,pusher,ids,trace):
    start=d.mocap_pos[mocap].copy()
    for i in range(n):
        d.mocap_pos[mocap]=start+(end-start)*((i+1)/n)
        mj.mj_step(m,d)
        trace.append(pusher_contact(m,d,pusher,ids[1],ids[2]))


@lru_cache(maxsize=16)
def device_for(seed):
    probe=json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes()))
    return g.hardware(probe,seed)


def choose_path(depth,fits,tangent):
    """Use depth and calibrated region only; nominal fixture axis is known.
    Height separates the 16mm neighbor from the taller target. Forecast a
    pure translation of its visible footprint with 2mm extra travel reserve.
    No simulator position, mass, future image or contact labels.
    """
    image=s.w.codec.decode(depth)
    height=(v.CAM[2]-image.astype(float))*1000
    if not np.isfinite(height).all():
        return None,0
    masks=(height>20, np.abs(height-16)<=2)
    points=[]
    for mask in masks:
        y,x=np.where(mask)
        if len(x)<100:
            return None,0
        points.append(1000*(v.world_xy(x-v.ROI,y-v.ROI,image[y,x].astype(float))-v.CAM[:2]))
    target,neighbor=points
    if t.c.mask_for(np.concatenate(points),fits) is None:
        return None,0
    for length in range(52,39,-1):
        for sign in (1,-1):
            unit=np.array(tangent)*sign
            if t.c.mask_for(np.concatenate((target,neighbor+(length+2)*unit)),fits) is not None:
                return sign,length
    return None,0


def simulate(job):
    m,direction,tangent,neighbor,park=bench(job)
    d=mj.MjData(m)
    ids=[m.geom(k).id for k in ("desk","target","other")]
    pusher=m.geom("pusher").id
    mocap=int(m.body_mocapid[m.body("pusher_body").id])
    body=m.body("neighbor").id
    scene,arm=job[-4],job[-1]
    if m.opt.timestep!=.002 or m.opt.gravity[2]!=-9.81:
        raise ValueError("timing")
    # No direct qpos/qvel relocation of either item. Only the prescribed mocap
    # path and pre-measurement horizontal press act on the simulated objects.
    d.xfrc_applied[body,:2]=-direction*t.drive(scene,0)
    mj.mj_step(m,d,nstep=800)
    before=measure(m,d,ids,pusher)
    d.xfrc_applied[:]=0.
    trace=[]
    sign,length=(1,54)
    if arm=="limited":
        sign,length=choose_path(before["depth"],device_for(job[4])["results"]["calibrated"],tangent)
    stroke=length+16 if sign is not None else 0
    if sign is not None:
        tangent=tangent*sign
    entry=neighbor-.028*tangent
    end=entry+stroke/1000*tangent
    if sign is not None:
        segment(m,d,mocap,np.array([*entry,.08]),600,pusher,ids,trace)
        segment(m,d,mocap,np.array([*entry,.008]),400,pusher,ids,trace)
        segment(m,d,mocap,np.array([*end,.008]),int(stroke*20),pusher,ids,trace)
        segment(m,d,mocap,np.array([*end,.08]),400,pusher,ids,trace)
        segment(m,d,mocap,np.array([*park,.08]),600,pusher,ids,trace)
    mj.mj_step(m,d,nstep=800)
    after=measure(m,d,ids,pusher)
    return dict(job=job,before=before,after=after,trace=trace,command_mm=stroke,
                model_timestep=m.opt.timestep,nominal_direction=tangent.tolist(),planned_mm=length,sign=sign)


def upper_mass(masses,delta,cop,inside):
    """Conditional bound: visible center ±0.5 mm per axis per read, moment
    ±0.5 mm, target body COM radius ≤4 mm, centered neighbor. Unknown yaw
    can move COM by ≤8 mm. No truth inputs. Mass envelope +4g is assumed.
    """
    base=a.solve(masses,delta,cop,inside)
    if base["reason"]!="valid":
        return dict(vote=None,upper=None,reason=base["reason"])
    target,neighbor=np.asarray(delta,dtype=float)
    rel=neighbor-target
    length=float(np.linalg.norm(rel))
    if length<MIN_MOVE:
        return dict(vote=None,upper=None,reason="short")
    unit=rel/length
    vis=2*VIS_ERR*np.abs(unit).sum()
    pressure=2*COP_ERR*np.abs(unit).sum()
    t_hi=float(target@unit+vis+2*COM_RADIUS)
    n_lo=float(neighbor@unit-vis)
    n_hi=float(neighbor@unit+vis)
    c_lo=float(np.asarray(cop)@unit-pressure)
    if n_lo<=t_hi:
        return dict(vote=None,upper=None,reason="overlap")
    fraction=float(np.clip((n_hi-c_lo)/(n_hi-t_hi),0,1))
    upper=(max(masses)+4)*fraction
    return dict(vote=True if upper<145 else None,upper=upper,
                reason="valid" if upper<145 else "uncertainty")


def sensor(data,job,device,i):
    args=job[:-3]
    keys=[*args[:5],None,None]
    keys[3]+=i*2000
    raw=[[p[:3] for p in step] for step in data["contacts"]]
    scale=s.w.integrate(s.w.pack(raw),[*device["origin"],device["angle"]],104)
    obs=r.table_scale.decide(*r.table_scale.sample(dict(args=keys,scale=scale),"stress"),800)
    mass=obs["estimate"] if obs["light"] is not None else None
    centers=q.center_measurements(data["contacts"],device,job[4]+i*1000000)
    return mass,centers


def rotation_change(p,q):
    p=np.asarray(p);q=np.asarray(q)
    a=np.clip(abs(float(p@q)),0,1)
    return float(np.rad2deg(2*np.arccos(a)))


def evaluate(row,device):
    job=row["job"]
    before,after=row["before"],row["after"]
    fits=device["results"]["calibrated"]
    first,second=[a.observe(x["depth"],16.,fits) for x in (before,after)]
    visible=first is not None and second is not None
    delta=second[0]-first[0] if visible else None
    inside=bool(visible and first[1] and second[1])
    observations=[sensor(d,job,device,i) for i,d in enumerate((before,after))]
    masses=[z[0] for z in observations]
    out=dict(args=job[:-3],neighbor_g=job[-3],offset=job[-2],arm=job[-1],command_mm=row["command_mm"],planned_mm=row["planned_mm"],sign=row["sign"],
             visible=visible,inside=inside,masses=masses,
             lost=max((x[1][2] or 0) for x in observations))
    p0=np.array(before["end"]["qpos"]);p1=np.array(after["end"]["qpos"])
    out.update(actual_mm=float(1000*np.linalg.norm(p1[7:9]-p0[7:9])),
               target_mm=float(1000*np.linalg.norm(p1[:2]-p0[:2])),
               target_rotation_deg=rotation_change(p0[3:7],p1[3:7]),
               neighbor_rotation_deg=rotation_change(p0[10:14],p1[10:14]),
               pusher_neighbor_steps=sum(z[0]>0 for z in row["trace"]),
               pusher_target_steps=sum(z[1]>0 for z in row["trace"]),
               pusher_other_steps=sum(z[2]>0 for z in row["trace"]),
               post_contact_steps=sum(any(z) for z in after["pusher"]),
               post_external=float(np.max(np.abs(after["external"]))),
               post_velocity=float(max(after["velocity"][200:700])),
               pre_velocity=float(max(before["velocity"][200:700])))
    for j,mode in enumerate(("grid","moment")):
        u,w=[z[1][j] for z in observations]
        cop=None if u is None or w is None else w-u
        result=a.solve(masses,delta,cop,inside)
        out[mode]=result["protected"]
        out[mode+"_reason"]=result["reason"]
        if mode=="moment":
            out["estimate"]=result["estimate"]
            out["budget"]=result["protected"]
            if out["budget"] is True and result["estimate"]+4+budget.allowance(delta[1]-delta[0],np.mean(masses),.5)>=145:
                out["budget"]=None
            b=upper_mass(masses,delta,cop,inside)
            out["bounded"]=b["vote"];out["upper"]=b["upper"];out["bound_reason"]=b["reason"]
    out["relative_mm"]=(float(np.linalg.norm(delta[1]-delta[0])) if visible else None)
    # These evaluator-only checks are not used to select a policy vote.
    return out


def stats(cases):
    z={m:q.d.count(cases,m) for m in MODES}
    for m in MODES:
        z[m]["partial"]=sum(x["lost"]>5 and x[m] is True for x in cases)
        z[m]["moving_or_contact"]=sum((x["post_velocity"]>.002 or x["post_contact_steps"]>0 or x["post_external"]>0) and x[m] is True for x in cases)
    z["n"]=len(cases)
    z["pushed"]=sum(x["pusher_neighbor_steps"]>0 for x in cases)
    z["target_contact"]=sum(x["pusher_target_steps"]>0 for x in cases)
    z["post_contact"]=sum(x["post_contact_steps"]>0 for x in cases)
    z["post_moving"]=sum(x["post_velocity"]>.002 for x in cases)
    z["post_external"]=sum(x["post_external"]>0 for x in cases)
    z["admitted"]=sum(x["sign"] is not None for x in cases)
    z["relative40"]=sum(x["relative_mm"] is not None and x["relative_mm"]>=40 for x in cases)
    z["usable40"]=sum(x["inside"] and x["relative_mm"] is not None and x["relative_mm"]>=40 for x in cases)
    z["neighbor_rotation_median"]=float(np.median([x["neighbor_rotation_deg"] for x in cases]))
    z["visible"]=sum(x["visible"] for x in cases)
    z["inside"]=sum(x["inside"] for x in cases)
    z["actual_mm"]=[float(np.min([x["actual_mm"] for x in cases])),float(np.median([x["actual_mm"] for x in cases])),float(np.max([x["actual_mm"] for x in cases]))]
    z["reasons"]={m:{k:sum(x[m+"_reason"]==k for x in cases) for k in sorted({x[m+"_reason"] for x in cases})} for m in ("grid","moment")}
    z["bound_reasons"]={k:sum(x["bound_reason"]==k for x in cases) for k in sorted({x["bound_reason"] for x in cases})}
    return z


def analyze(rows,split,probe):
    if [tuple(x["job"]) for x in rows]!=jobs(split):
        raise ValueError("cohort mismatch")
    devices={k:g.hardware(probe,k) for k in SEEDS[split]}
    if not all(g.valid_device(x) for x in devices.values()):
        raise ValueError("invalid device")
    cases=[evaluate(x,devices[x["job"][4]]) for x in rows]
    groups={arm:stats([x for x in cases if x["arm"]==arm]) for arm in ARMS}
    groups.update(all=stats(cases),**{scene:stats([x for x in cases if x["args"][-1]==scene]) for scene in SCENES})
    by_offset={str(i):stats([x for x in cases if x["offset"]==i]) for i in OFFSETS}
    z=groups["limited"]
    # A useful long-stroke bounded candidate must retain >=25% of true lights
    # without false-light, partial support or measurements taken under motion/contact.
    passed=(all(x["pusher_neighbor_steps"]>0 for x in cases if x["sign"] is not None)
            and z["usable40"]>=z["n"]/2
            and z["bounded"]["light"]>=z["n"]/8
            and all(groups["all"]["bounded"][k]==0 for k in ("heavy_as_light","partial","moving_or_contact"))
            and not groups["all"]["target_contact"])
    return dict(cases=cases,groups=groups,by_offset=by_offset,passed=passed)


def collect(task):
    path,items=task
    rows=[simulate(x) for x in items]
    path.write_bytes(lzma.compress(json.dumps(rows,separators=(",",":"),allow_nan=False).encode(),preset=3))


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
    if split=="holdout":
        check_dev(root)
    probe=json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes()))
    if opt.action=="smoke":
        job=("dev","box",37,46,9949000,155,"gap",8,4,"plane")
        row=simulate(job)
        result=evaluate(row,g.hardware(probe,job[4]))
        with (root/"smoke-raw.xz").open("xb") as f:
            f.write(lzma.compress(json.dumps(row,separators=(",",":"),allow_nan=False).encode(),preset=3))
        r.write_json(root/"smoke.json",result)
        print(result)
        return
    out=root/split
    if opt.action=="collect":
        out.mkdir(exist_ok=False,parents=True)
        cohort=jobs(split)
        tasks=[(out/f"{i:03}.xz",cohort[i:i+4]) for i in range(0,len(cohort),4)]
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(collect,tasks))
    rows=[x for p in sorted(out.glob("[0-9]*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    result=json.loads(json.dumps(analyze(rows,split,probe),allow_nan=False))
    if opt.action=="verify":
        if result!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        r.write_json(out/"summary.json",result)
        if split=="dev" and result["passed"]:
            r.write_json(root/"frozen.json",manifest(root))
    print(split,result["passed"],result["groups"])


if __name__=="__main__":
    main()
