"""Read-only cross-arm mapping of v0.76 depth candidates into stock joint paths."""
from collections import Counter
from itertools import islice
import argparse
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots import robot_bench as bench
from robot_grasp.robots.robot_adapter import ARMS, G, Robot, robot_spec
from robot_grasp.vision import novel_depth_proposals as vision

ROBOTS = ("panda", "so101")
DEV = tuple(range(5891000,5891004))
HOLDOUT = tuple(range(5890100,5890112))
DIMS = {"dev": ((44,30,20),(50,34,36),(62,42,48),(76,68,40)),
        "holdout": ((52,30,20),(47,35,28),(54,43,44),(46,33,60),(72,65,38))}
STRIDE = 10
CAP = .10


def fixtures(split):
    return tuple(vision.Fixture(f"{split}_{i}", "box", dims) for i,dims in enumerate(DIMS[split]))


def scene(arm, item):
    s=robot_spec(ARMS[arm])
    s.option.timestep=bench.DT
    w=s.worldbody
    w.add_geom(name="desk",type=G.mjGEOM_BOX,pos=[.37,0,-.035],size=[.49,.43,.035])
    b=w.add_body(name="cube",pos=[.39,-.12,item.dimensions_mm[2]/2000])
    b.add_freejoint(name="cube_free")
    size=np.asarray(item.dimensions_mm)/2000
    if item.shape=="box":
        b.add_geom(name="cube_geom",type=G.mjGEOM_BOX,size=size,mass=.05)
    elif item.shape=="cylinder" and size[0]==size[1]:
        b.add_geom(name="cube_geom",type=G.mjGEOM_CYLINDER,size=[size[0],size[2],0],mass=.05)
    else:
        raise ValueError("requires a box or round cylinder")
    return s.compile()


class PlanTrial(bench.Trial):
    """Use stock planner unchanged; only setup and visual pick input differ."""
    def __init__(self, robot, item):
        self.robot=robot
        self.item=item
        self.config=ARMS[robot]
        self.m=scene(robot,item)
        self.arm=Robot(self.config,self.m)
        self.d=self.arm.d

    def reset(self, seed):
        mj.mj_resetData(self.m,self.d)
        xy,yaw=vision.pose(seed)
        self.d.qpos[:self.arm.n]=self.d.ctrl[:self.arm.n]=self.config.home
        self.d.qpos[self.arm.jaws]=np.asarray(self.config.signs)*.032
        self.d.joint("cube_free").qpos[:]=[*xy,self.item.dimensions_mm[2]/2000,*bench.quat(yaw)]
        mj.mj_forward(self.m,self.d)

    def pick_pose(self):
        return np.asarray(self.candidate["xy_m"]),self.candidate["yaw_deg"]

    def grasp_geometry(self):
        return self.candidate["tcp_z_guess_m"],self.candidate["yaw_deg"],(0.,0.)


def pair_mask(m,a,b):
    return bool((m.geom_contype[a]&m.geom_conaffinity[b]) or
                (m.geom_contype[b]&m.geom_conaffinity[a]))


class Geometry:
    def __init__(self,e):
        self.e=e
        self.m=e.m
        self.d=mj.MjData(e.m)
        self.d.qpos[:]=e.d.qpos
        self.d.qvel[:]=e.d.qvel
        m=self.m
        self.desk=m.geom("desk").id
        self.item=m.geom("cube_geom").id
        root=m.body_rootid[m.geom_bodyid[self.item]]
        moving=[i for i in range(m.ngeom) if m.body_weldid[m.geom_bodyid[i]]!=0
                and m.body_rootid[m.geom_bodyid[i]]!=root]
        self.groups={k:[(g,target) for g in moving if pair_mask(m,g,target)]
                     for k,target in (("desk",self.desk),("object",self.item))}
        self.pads=tuple(tuple(g for g in moving if m.geom_bodyid[g]==f
                             and m.geom_type[g]==G.mjGEOM_BOX and pair_mask(m,g,self.desk))
                        for f in e.arm.fingers)
        assert all(self.pads) and all(self.groups.values())
        self.groups["pad_desk"]=[(g,self.desk) for gs in self.pads for g in gs]

    def set(self,q,width):
        self.d.qpos[:self.e.arm.n]=q
        self.d.qpos[self.e.arm.jaws]=np.asarray(self.e.config.signs)*width/2
        mj.mj_kinematics(self.m,self.d)

    def interval(self,g,axis):
        d,m=self.d,self.m
        center=float(d.geom_xpos[g]@axis)
        ext=float(np.abs(d.geom_xmat[g].reshape(3,3).T@axis)@m.geom_size[g])
        return center-ext,center+ext

    def gap(self,yaw):
        # Local finger boxes envelope, projected along desired world closing direction.
        r=np.deg2rad(yaw)
        axis=np.array([-np.sin(r),np.cos(r),0.])
        sides=[(min(self.interval(g,axis)[0] for g in gs),
                max(self.interval(g,axis)[1] for g in gs)) for gs in self.pads]
        a,b=sorted(sides,key=lambda i:sum(i))
        return float(b[0]-a[1])

    def label(self,g):
        return dict(geom=int(g),body=self.m.body(int(self.m.geom_bodyid[g])).name)

    def distance(self,group,i):
        dist,g,t=min((mj.mj_geomDistance(self.m,self.d,a,b,CAP,None),a,b)
                    for a,b in self.groups[group])
        return dict(distance_m=float(dist),index=int(i),robot_geom=self.label(g),target_geom=self.label(t))

    def inspect(self,path,width):
        indices=sorted(set(range(0,len(path),STRIDE))|{len(path)-1})
        out={}
        for i in indices:
            self.set(path[i],width)
            for group in self.groups:
                r=self.distance(group,i)
                if group not in out or r["distance_m"]<out[group]["distance_m"]:
                    out[group]=r
        return dict(n_samples=len(indices),n_command_samples=len(path),minimum=out)

    def terminal(self,q,width,p):
        self.set(q,width)
        arm=self.e.arm
        r=self.d.xmat[arm.hand].reshape(3,3)
        tcp=self.d.xpos[arm.hand]+r@arm.tcp
        expected=np.r_[p["xy_m"],p["tcp_z_guess_m"]]
        yaw=np.deg2rad(p["yaw_deg"])
        target=bench.rotation(p["yaw_deg"])@arm.frame
        # Principal angle of relative rotation; independent of solver state.
        angle=float(np.arccos(np.clip((np.trace(r.T@target)-1)/2,-1,1)))
        axis=np.array([-np.sin(yaw),np.cos(yaw),0.])
        gap=self.gap(p["yaw_deg"])
        self.set(q,vision.MAX_OPEN)
        stock=self.gap(p["yaw_deg"])
        self.set(q,width)
        return dict(tcp_m=tcp.tolist(),position_residual_m=float(np.linalg.norm(tcp-expected)),
                    orientation_residual_rad=angle,closing_axis_abs_dot=float(abs(r[:,1]@axis)),
                    pad_envelope_gap_m=gap,stock64_pad_gap_m=stock,
                    min_joint_margin_rad=float(np.min(np.minimum(q-arm.lo,arm.hi-q))),
                    q_rad=q.tolist(),minimum={k:self.distance(k,0) for k in self.groups})

    def pad_witness(self):
        # Rigidly transform compiled pad boxes from home to ideal downward target.
        self.set(np.asarray(self.e.config.home),.04)
        arm=self.e.arm
        d,m=self.d,self.m
        rh=d.xmat[arm.hand].reshape(3,3)
        target=arm.frame
        rows=[]
        for gs in self.pads:
            for g in gs:
                c=rh.T@(d.geom_xpos[g]-d.xpos[arm.hand])
                r=rh.T@d.geom_xmat[g].reshape(3,3)
                zmax=float(c[2]+np.abs(r[2])@m.geom_size[g])
                for h in (.010,.015):
                    center=np.array([.39,-.12,h])+target@(c-arm.tcp)
                    axes=target@r
                    zmin=float(center[2]-np.abs(axes[2])@m.geom_size[g])
                    rows.append(dict(**self.label(g),local_zmax_m=zmax,tcp_z_m=h,desk_plane_clearance_m=zmin))
        return rows


def plan_row(e,item,seed,slot,p):
    base=dict(arm=e.robot,identity=item.key,seed=seed,slot=slot,candidate=p)
    if p is None:
        return dict(**base,status="no_proposal")
    width=p["requested_open_m"]
    _,yaw=vision.pose(seed)
    truth=vision.true_width(item,yaw,p["yaw_deg"])
    base.update(true_span_m=truth,true_open_m=truth+vision.ALLOWANCE)
    if not p["width_pass"]:
        return dict(**base,status="width_reject")
    e.candidate=p
    geom=Geometry(e)
    q0=e.d.qpos.copy()
    t=e.d.time
    paths={}
    try:
        for phase,path in islice(e.plan(),2):
            paths[phase]=path
    except ValueError as err:
        if not str(err).startswith("IK at"):
            raise
        return dict(**base,status="ik_failure",failed_stage="lower" if paths else "approach",
                    error=str(err))
    assert list(paths)==["approach","lower"]
    # Exact commanded joint interpolation includes home samples.
    assert np.array_equal(paths["approach"][0],np.asarray(e.config.home))
    sweep={k:geom.inspect(path,width) for k,path in paths.items()}
    terminal=geom.terminal(paths["lower"][-1],width,p)
    if t!=e.d.time or not np.array_equal(q0,e.d.qpos):
        raise RuntimeError("preflight altered simulation state")
    pass_geom=all(x["distance_m"]>=0 for phase in sweep.values() for x in phase["minimum"].values())
    return dict(**base,status="planned",sweep=sweep,terminal=terminal,
                sampled_nonpenetrating=pass_geom,
                actual_pad_width_pass=bool(terminal["pad_envelope_gap_m"]>=truth+vision.ALLOWANCE))


def run(split):
    seeds=DEV if split=="dev" else HOLDOUT
    rows=[]
    inputs=[]
    for item in fixtures(split):
        m=vision.scene(item)
        d=mj.MjData(m)
        envs={a:PlanTrial(a,item) for a in ROBOTS}
        with mj.Renderer(m,height=vision.PIXELS,width=vision.PIXELS) as renderer:
            for seed in seeds:
                depth=vision.capture(m,d,renderer,item,seed)
                observation=vision.evaluate(depth,item,seed,"clean")
                inputs.append(observation)
                candidates=observation["observation"]["plans"].get("oriented",[None,None])
                for arm,e in envs.items():
                    e.reset(seed)
                    for slot,p in enumerate(candidates):
                        rows.append(plan_row(e,item,seed,slot,p))
        print(item.key,"complete",flush=True)
    witnesses={}
    for arm in ROBOTS:
        e=PlanTrial(arm,fixtures("dev")[0])
        e.reset(5892000)
        witnesses[arm]=Geometry(e).pad_witness()
    return dict(split=split,rows=rows,inputs=inputs,witnesses=witnesses)


def integrity(data):
    split=data["split"]
    seeds=DEV if split=="dev" else HOLDOUT
    keys={(a,i.key,s,j) for a in ROBOTS for i in fixtures(split) for s in seeds for j in (0,1)}
    rows=data["rows"]
    assert len(rows)==len(keys) and {(r["arm"],r["identity"],r["seed"],r["slot"]) for r in rows}==keys
    for r in rows:
        if r["status"]=="planned":
            t=r["terminal"]
            assert t["position_residual_m"]<=.000081 and t["orientation_residual_rad"]<=.00101
            assert t["closing_axis_abs_dot"]>.99999
            assert r["sweep"]["approach"]["n_samples"]==81 and r["sweep"]["lower"]["n_samples"]==54
            assert r["sampled_nonpenetrating"]==all(
                x["distance_m"]>=0 for phase in r["sweep"].values() for x in phase["minimum"].values())
    for arm,expected in (("panda",.0016),("so101",-.001)):
        w=data["witnesses"][arm]
        # Panda central pad vs SO101 distal both reach same z as some other pad box geoms.
        assert abs(min(r["desk_plane_clearance_m"] for r in w if r["tcp_z_m"]==.010)-expected)<1e-9
        assert abs(min(r["desk_plane_clearance_m"] for r in w if r["tcp_z_m"]==.015)-expected-.005)<1e-9


def summarize(data):
    def group(rows):
        planned=[r for r in rows if r["status"]=="planned"]
        bad=lambda r,k:any(p["minimum"][k]["distance_m"]<0 for p in r["sweep"].values())
        return dict(n=len(rows),status=dict(Counter(r["status"] for r in rows)),
                    width_pass=sum(r["status"] in ("planned","ik_failure") for r in rows),
                    ik_failed_stage=dict(Counter(r["failed_stage"] for r in rows if r["status"]=="ik_failure")),
                    actual_width_pass=sum(r["actual_pad_width_pass"] for r in planned),
                    sampled_nonpenetrating=sum(r["sampled_nonpenetrating"] for r in planned),
                    both=sum(r["sampled_nonpenetrating"] and r["actual_pad_width_pass"] for r in planned),
                    desk_penetration=sum(bad(r,"desk") for r in planned),
                    pad_desk_penetration=sum(bad(r,"pad_desk") for r in planned),
                    object_penetration=sum(bad(r,"object") for r in planned),
                    by_scene_both=len({(r["identity"],r["seed"]) for r in planned
                                       if r["sampled_nonpenetrating"] and r["actual_pad_width_pass"]}))
    return {arm:dict(total=group([r for r in data["rows"] if r["arm"]==arm]),
                     identities={i.key:group([r for r in data["rows"] if r["arm"]==arm and r["identity"]==i.key])
                                 for i in fixtures(data["split"])}) for arm in ROBOTS}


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
