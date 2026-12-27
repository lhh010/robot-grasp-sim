"""Isolated rigid-box physical experiment: camera half-height versus tool height floor."""
from collections import Counter, deque
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots import novel_arm_preflight as pre
from robot_grasp.robots import novel_support as support
from robot_grasp.robots import robot_bench as bench
from robot_grasp.vision import novel_depth_proposals as vision

DEV=tuple(range(5901000,5901004))
HOLDOUT=tuple(range(5900100,5900112))
DIMS={"dev":((45,28,18),(48,33,22),(58,39,34),(70,66,38)),
      "holdout":((50,34,18),(49,36,22),(55,41,38),(45,32,58),(74,65,42))}
FLOOR={"panda":.012,"so101":.013}
POLICIES=("half","floor")
OPEN=.064
GRIP=.435
LIFT=.080
LIFT_WINDOW=10


def fixtures(split):
    return tuple(vision.Fixture(f"{split}_{i}","box",dims) for i,dims in enumerate(DIMS[split]))


def physics(m,desk,item):
    m.opt.timestep=bench.DT
    m.opt.cone=mj.mjtCone.mjCONE_ELLIPTIC
    m.opt.impratio=5
    m.geom_friction[desk]=[.85,.005,.0001]
    m.geom_friction[item]=[1.6,.01,.001]
    m.geom_condim[item]=4


def surface_speed_bound(item,velocity):
    radius=np.hypot(item.dimensions_mm[0],item.dimensions_mm[2])/2000
    return float(np.linalg.norm(velocity[:3])+radius*np.linalg.norm(velocity[3:]))


def observed_fixture(item,seed,m,d,renderer,*,return_depth=False):
    mj.mj_resetData(m,d)
    xy,yaw=vision.pose(seed)
    d.qpos[:]=[*xy,item.dimensions_mm[2]/2000+.002,*bench.quat(yaw)]
    mj.mj_forward(m,d)
    for _ in range(800):
        mj.mj_step(m,d)
    mj.mj_forward(m,d)
    q=d.qpos.copy()
    v=d.qvel.copy()
    if item.shape=="cylinder":
        if not surface_speed_bound(item,v)<.001:
            raise ValueError("cylinder not settled at capture")
    else:
        assert np.linalg.norm(v)<.001
    renderer.update_scene(d,camera="overhead")
    renderer.enable_depth_rendering()
    try:
        depth=renderer.render().astype("<f4",copy=True)
    finally:
        renderer.disable_depth_rendering()
    assert np.array_equal(q,d.qpos) and np.array_equal(v,d.qvel)
    obs=vision.propose(depth)
    candidate=next((p for p in obs["plans"].get("oriented",[]) if p["width_pass"]),None)
    result = dict(seed=seed,identity=item.key,dimensions_mm=item.dimensions_mm,
                qpos=q.tolist(),qvel=v.tolist(),depth_sha256=hashlib.sha256(depth.tobytes()).hexdigest(),
                observation=obs,candidate=candidate)
    return (result,depth) if return_depth else result


def height_for(arm,p,policy):
    h=p["tcp_z_guess_m"]
    return max(h,FLOOR[arm]) if policy=="floor" else h


def lift_sample(initial_z,z,forces,desk_load):
    return bool(z-initial_z>=LIFT and min(forces)>.01 and desk_load<.01)


def separated(gap_to_fingers,jaw_load):
    return bool(gap_to_fingers>.001 and jaw_load<.01)


class Trial(pre.PlanTrial):
    def __init__(self,arm,item):
        super().__init__(arm,item)
        self.body=self.m.body("cube").id
        self.object_geom=self.m.geom("cube_geom").id
        self.desk=self.m.geom("desk").id
        physics(self.m,self.desk,self.object_geom)
        self.box=support.Box(tuple(np.asarray(item.dimensions_mm)/2000),((2,1),))
        if item.shape=="cylinder":
            self.box=support.Cylinder(item.dimensions_mm[0]/2000,item.dimensions_mm[2]/2000)

    def reset_observation(self,obs):
        d=self.d
        mj.mj_resetData(self.m,d)
        d.qpos[:self.arm.n]=d.ctrl[:self.arm.n]=self.config.home
        d.qpos[self.arm.jaws]=np.asarray(self.config.signs)*OPEN/2
        d.joint("cube_free").qpos[:]=obs["qpos"]
        d.joint("cube_free").qvel[:]=obs["qvel"]
        mj.mj_forward(self.m,d)
        self.initial_z=float(d.xpos[self.body,2])
        self.initial_hash=support.state_digest(d.qpos,d.qvel,d.ctrl)

    def overlaps(self,top,h):
        g=pre.Geometry(self)
        g.set(np.asarray(self.config.home),OPEN)
        arm=self.arm
        rot=g.d.xmat[arm.hand].reshape(3,3)
        target=arm.frame
        out=[]
        for side in g.pads:
            bounds=[]
            for i in side:
                c=rot.T@(g.d.geom_xpos[i]-g.d.xpos[arm.hand])
                r=rot.T@g.d.geom_xmat[i].reshape(3,3)
                center=np.array([0.,0.,h])+target@(c-arm.tcp)
                ext=np.abs((target@r)[2])@g.m.geom_size[i]
                bounds.append((center[2]-ext,center[2]+ext))
            out.append(float(max(0.,min(top,max(x[1] for x in bounds))-max(0.,min(x[0] for x in bounds)))))
        return out

    def plan_gate(self,p):
        self.candidate=p
        q=self.d.qpos.copy()
        try:
            paths=list(self.plan())
        except ValueError as e:
            if not str(e).startswith("IK at"):
                raise
            return None,dict(status="ik_reject",error=str(e))
        g=pre.Geometry(self)
        minima={}
        for phase,path in paths:
            if phase in ("approach","lower"):
                minima[phase]=g.inspect(path,OPEN)["minimum"]
            else:
                # No fixed-start object query on carried stages; check desk at both opening bounds.
                mm={}
                for width in (0.,OPEN):
                    for i in sorted(set(range(0,len(path),pre.STRIDE))|{len(path)-1}):
                        g.set(path[i],width)
                        sample=g.distance("desk",i)
                        sample["width_m"]=width
                        if "desk" not in mm or sample["distance_m"]<mm["desk"]["distance_m"]:
                            mm["desk"]=sample
                minima[phase]=mm
        assert np.array_equal(q,self.d.qpos) and self.d.time==0.
        bad=[phase for phase,groups in minima.items() if any(r["distance_m"]<0 for r in groups.values())]
        return paths,dict(status="geometry_reject" if bad else "admitted",failed_phases=bad,minima=minima)

    def contact_sample(self,phase):
        d,m=self.d,self.m
        forces=np.zeros(2)
        desk_load=0.
        bad=[]
        v=np.empty(6)
        for j,c in enumerate(d.contact):
            if c.efc_address<0:
                continue
            a,b=map(int,c.geom)
            ba,bb=map(int,m.geom_bodyid[[a,b]])
            mj.mj_contactForce(m,d,j,v)
            f=float(v[0])
            if a==self.object_geom or b==self.object_geom:
                other=b if a==self.object_geom else a
                body=int(m.geom_bodyid[other])
                if other==self.desk:
                    desk_load+=f
                    continue
                if body in self.arm.fingers:
                    forces[self.arm.fingers.index(body)]+=f
                    if phase not in ("approach","lower") or f<=.01:
                        continue
            elif m.body_weldid[ba]==m.body_weldid[bb]:
                continue
            if f>.01:
                bad.append(dict(geoms=[a,b],bodies=[m.body(ba).name,m.body(bb).name],force_N=f))
        return forces,desk_load,bad

    def separation(self):
        d=mj.MjData(self.m)
        d.qpos[:]=self.d.qpos
        mj.mj_kinematics(self.m,d)
        geoms=[g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] in self.arm.fingers
               and pre.pair_mask(self.m,g,self.object_geom)]
        return float(min(mj.mj_geomDistance(self.m,d,g,self.object_geom,.1,None) for g in geoms))

    def execute(self,paths):
        d,m=self.d,self.m
        digest=hashlib.sha256()
        peak=0.
        peak_N=0.
        count=0
        lift_good=False
        first_lift=None
        released=False
        release={}
        dwell=deque(maxlen=support.WINDOW)
        bad={}
        stage_rows={}
        for phase,path in paths:
            self.phase=phase
            stage_peak=0.
            min_gap=float("inf")
            max_gap=-float("inf")
            for i,(q,qd) in enumerate(zip(path[1:],np.diff(path,axis=0)/bench.DT)):
                gap=self.arm.opening()
                effort=150*(OPEN-gap) if phase in ("approach","lower","release","retreat") else self.closing_effort(GRIP,i)
                self.arm.step(q,qd,effort)
                f,desk,c=self.contact_sample(phase)
                rise=float(d.xpos[self.body,2])-self.initial_z
                peak=max(peak,rise)
                stage_peak=max(stage_peak,rise)
                peak_N=max(peak_N,float(max(f)))
                gap=self.arm.opening()
                min_gap=min(min_gap,gap)
                max_gap=max(max_gap,gap)
                for v in c:
                    key=tuple(sorted(v["geoms"]))
                    if key not in bad:
                        bad[key]=dict(**v,phase=phase,step=i)
                if phase in ("lift","carry") and lift_sample(self.initial_z,float(d.xpos[self.body,2]),f,desk):
                    count+=1
                    if count>=LIFT_WINDOW and not lift_good:
                        first_lift=dict(phase=phase,step=i,rise_m=rise,normal_N=f.tolist(),desk_N=desk)
                        lift_good=True
                else:
                    count=0
                if phase=="retreat":
                    dwell.append(support.sample(m,d,body=self.body,geom=self.object_geom,desk=self.desk,
                                                box=self.box,fingers=self.arm.fingers))
                digest.update(bytes.fromhex(support.state_digest(d.qpos,d.qvel,d.ctrl)))
            stage_rows[phase]=dict(peak_rise_m=stage_peak,min_gap_m=min_gap,max_gap_m=max_gap,
                                   gap_target_m=OPEN if phase in ("approach","lower","release","retreat") else None)
            if phase=="release":
                distance=self.separation()
                released=separated(distance,float(sum(f)))
                release=dict(distance_m=distance,jaw_load_N=float(sum(f)),gap_m=self.arm.opening(),
                             old_release=bool(max(f)==0 and self.arm.opening()>.06),released=released)
        placed=support.placement(list(dwell),released)
        success=bool(lift_good and released and placed and not bad)
        return dict(status="executed",success=success,lift=lift_good,first_lift=first_lift,
                    peak_rise_m=peak,peak_finger_N=peak_N,release=release,placement=placed,
                    collision=bool(bad),collisions=list(bad.values()),settle=list(dwell),
                    stages=stage_rows,trajectory_sha256=digest.hexdigest(),final_qpos=d.qpos.tolist())


def trial(e,obs,policy):
    e.reset_observation(obs)
    base=dict(arm=e.robot,seed=obs["seed"],identity=obs["identity"],policy=policy,initial_hash=e.initial_hash)
    p=obs["candidate"]
    if p is None:
        return dict(**base,status="width_or_perception_reject",success=False)
    h=height_for(e.robot,p,policy)
    candidate=dict(p,tcp_z_guess_m=h)
    overlaps=e.overlaps(obs["observation"]["top_m"],h)
    base.update(candidate=candidate,original_height_m=p["tcp_z_guess_m"],changed=h!=p["tcp_z_guess_m"],overlap_m=overlaps)
    if min(overlaps)<.005:
        return dict(**base,status="overlap_reject",success=False)
    paths,gate=e.plan_gate(candidate)
    base["preflight"]=gate
    if gate["status"]!="admitted":
        return dict(**base,status=gate["status"],success=False)
    return dict(**base,**e.execute(paths))


def run(split):
    seeds=DEV if split=="dev" else HOLDOUT
    rows=[]
    inputs=[]
    for item in fixtures(split):
        m=vision.scene(item)
        physics(m,m.geom("desk").id,m.geom("shape").id)
        d=mj.MjData(m)
        envs={a:Trial(a,item) for a in pre.ROBOTS}
        with mj.Renderer(m,height=vision.PIXELS,width=vision.PIXELS) as renderer:
            for seed in seeds:
                obs=observed_fixture(item,seed,m,d,renderer)
                inputs.append(obs)
                for arm,e in envs.items():
                    for p in POLICIES:
                        rows.append(trial(e,obs,p))
        print(item.key,"complete",flush=True)
    return dict(split=split,inputs=inputs,rows=rows)


def integrity(data):
    seeds=DEV if data["split"]=="dev" else HOLDOUT
    keys={(a,i.key,s,p) for i in fixtures(data["split"]) for s in seeds for a in pre.ROBOTS for p in POLICIES}
    rows=data["rows"]
    assert len(rows)==len(keys) and {(r["arm"],r["identity"],r["seed"],r["policy"]) for r in rows}==keys
    by={(r["arm"],r["identity"],r["seed"],r["policy"]):r for r in rows}
    for key in keys:
        if key[-1]!="half":
            continue
        a,b=by[key],by[(*key[:-1],"floor")]
        assert a["initial_hash"]==b["initial_hash"]
        if not b.get("changed",False):
            assert {k:v for k,v in a.items() if k!="policy"}=={k:v for k,v in b.items() if k!="policy"}
        for r in (a,b):
            if r["status"]=="executed":
                assert r["success"]==bool(r["lift"] and r["release"]["released"] and r["placement"] and not r["collision"])
                assert r["placement"]==support.placement(r["settle"],r["release"]["released"])


def summarize(data):
    def group(rows):
        ex=[r for r in rows if r["status"]=="executed"]
        return dict(n=len(rows),status=dict(Counter(r["status"] for r in rows)),
                    success=sum(r["success"] for r in rows),executed=len(ex),
                    changed=sum(r.get("changed",False) for r in rows),
                    lift=sum(r["lift"] for r in ex),release=sum(r["release"]["released"] for r in ex),
                    placement=sum(r["placement"] for r in ex),collisions=sum(r["collision"] for r in ex),
                    peak_finger_N=max((r["peak_finger_N"] for r in ex),default=None))
    return {a:{p:dict(total=group([r for r in data["rows"] if r["arm"]==a and r["policy"]==p]),
                      identities={i.key:group([r for r in data["rows"] if r["arm"]==a and r["policy"]==p and r["identity"]==i.key])
                                  for i in fixtures(data["split"])}) for p in POLICIES} for a in pre.ROBOTS}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split",choices=("dev","holdout"))
    mode.add_argument("--read",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.read:
        data=json.loads(gzip.decompress(a.read.read_bytes()))
    else:
        data=run(a.split)
        (a.out/"rows.json.gz").write_bytes(gzip.compress((json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode(),mtime=0))
    integrity(data)
    summary=json.dumps(summarize(data),sort_keys=True,indent=2)+"\n"
    (a.out/"summary.json").write_text(summary)
    print(summary,end="")


if __name__=="__main__":
    main()
