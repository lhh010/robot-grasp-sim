"""Observe retention before jaw collision on unchanged terminal-yaw trajectories."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from robot_grasp.so101 import collision_attribution as prior

yaw = prior.yaw
LOW_N=.015
HOLD=30
LOSS=10
PRE_RELEASE=("lift","carry","place")
SEEDS={"replay":(5720100,5720101), "dev":(5741000,5741001),
       "holdout":tuple(range(5740100,5740112))}


def low_flags(load):
    left,right=(x<=LOW_N for x in load)
    return dict(either=left or right,both=left and right,left_only=left and not right,
                right_only=right and not left)


class Streak:
    def __init__(self):
        self.active=None
        self.first_excursion=None
        self.confirmed=None
        self.censored=None

    def update(self,low,state,last_bilateral,ring):
        if not low:
            self.active=None
            return
        if self.active is None:
            self.active=dict(onset=state,count=0,last_bilateral=last_bilateral,
                             preceding=list(ring))
            if self.first_excursion is None:
                self.first_excursion=state
        self.active["count"]+=1
        if self.active["count"]==LOSS and self.confirmed is None:
            self.confirmed=dict(self.active,confirmation=state)

    def finish(self):
        if self.active is not None and self.active["count"]<LOSS and self.confirmed is None:
            self.censored=dict(onset=self.active["onset"],count=self.active["count"])
        return dict(first_excursion=self.first_excursion,confirmed=self.confirmed,censored=self.censored)


def contact_observations(env):
    m,d=env.m,env.d
    fingers=env.arm.fingers
    desk=m.geom("desk").id
    slip=[[],[]]; labels=[set(),set()]; desk_n=0.; jaw_n=0.
    w=np.empty(6)
    for i,c in enumerate(d.contact):
        a,b=map(int,c.geom)
        if b in env.parts: a,b=b,a
        body_a,body_b=int(m.geom_bodyid[a]),int(m.geom_bodyid[b])
        if c.efc_address<0:
            continue
        if a in env.parts and body_b in fingers:
            k=fingers.index(body_b)
            if c.dim>=3:
                j=c.efc_address
                slip[k].append(float(np.hypot(*d.efc_vel[j+1:j+3])))
            mj.mj_contactForce(m,d,i,w)
            if w[0]>.01:
                labels[k].add((a,m.geom(a).name,b,m.geom(b).name))
        elif a in env.parts and b==desk:
            mj.mj_contactForce(m,d,i,w);desk_n+=float(w[0])
        elif body_a in fingers and body_b in fingers and body_a!=body_b:
            mj.mj_contactForce(m,d,i,w);jaw_n=max(jaw_n,float(w[0]))
    vals=slip[0]+slip[1]
    return dict(slip_count=[len(x) for x in slip],slip_m_s=float(np.median(vals)) if vals else None,
                contacts=[sorted(x) for x in labels],desk_N=desk_n,jaw_point_max_N=jaw_n)


class RetentionTrial(prior.TraceTrial):
    def reset(self,*a,**kw):
        super().reset(*a,**kw)
        joints=self.m.body_jntadr[self.arm.fingers]
        self.slide_dofs=self.m.jnt_dofadr[joints]
        self.slide_pre=None
        self.arm_count=0;self.acquired=None;self.last_bilateral=None
        self.loss={k:Streak() for k in low_flags([0.,0.])}
        self.first_jaw=None;self.first_desk=None;self.damage_state=None
        self.ring=deque(maxlen=10);self.samples=[]
        self.finished=None;self.last_state=None

    def run(self,*a,**kw):
        step=self.arm.step
        def record(q,qd,effort):
            self.slide_pre=dict(q=self.d.qpos[self.arm.jaws].tolist(),
                                v=self.d.qvel[self.slide_dofs].tolist(),t=float(self.d.time))
            return step(q,qd,effort)
        with patch.object(self.arm,"step",record):
            yield from super().run(*a,**kw)

    def retention_state(self,contacts):
        d=self.d
        rot=d.xmat[self.arm.hand].reshape(3,3)
        rel=rot.T@(d.xpos[self.body]-d.xpos[self.arm.hand])
        relative_rot=rot.T@d.xmat[self.body].reshape(3,3)
        post=d.qpos[self.arm.jaws]
        return dict(tick=self.tick,phase=self.phase,post_s=float(d.time),
                    solver_cup_in_hand_m=rel.tolist(),solver_cup_rot_hand=relative_rot.tolist(),
                    solver_cup_z_m=float(d.xpos[self.body,2]),solver_cup_up_z=float(d.xmat[self.body].reshape(3,3)[2,2]),
                    slide_pre=self.slide_pre,slide_post=post.tolist(),
                    slide_velocity_post=d.qvel[self.slide_dofs].tolist(),
                    midpoint_m=float((post[0]-post[1])/2),gap_m=float(self.arm.opening()),
                    load_N=self.force.tolist(),effort=self.step_state["effort"],
                    jaw_ctrl=d.ctrl[self.arm.n:].tolist(),**contacts)

    def measure(self):
        super().measure()
        if self.phase not in PRE_RELEASE:
            if self.acquired is not None and self.finished is None:
                self.finished={k:v.finish() for k,v in self.loss.items()}
            return
        c=contact_observations(self)
        bilateral=min(self.force)>LOW_N
        if self.acquired is None:
            self.arm_count=self.arm_count+1 if (self.phase in ("lift","carry") and bilateral
                         and self.d.xpos[self.body,2]>.075) else 0
        state=self.retention_state(c) if (self.acquired is not None or self.arm_count==HOLD or
                     c["jaw_point_max_N"]>.01 or self.damaged) else None
        if self.first_jaw is None and c["jaw_point_max_N"]>.01:
            self.first_jaw=state
        if self.damaged and self.damage_state is None:
            self.damage_state=state
        if self.arm_count==HOLD and self.acquired is None:
            self.acquired=state
        if self.acquired is None:
            return
        self.last_state=state
        if bilateral:
            self.last_bilateral=state
        for k,low in low_flags(self.force).items():
            self.loss[k].update(low,state,self.last_bilateral,self.ring)
        if self.first_desk is None and c["desk_N"]>.01:
            self.first_desk=state
        if self.tick%50==0:
            self.samples.append(state)
        self.ring.append(state)

    def retention(self):
        if self.finished is None:
            self.finished={k:v.finish() for k,v in self.loss.items()}
        return dict(acquired=self.acquired,loss=self.finished,first_jaw=self.first_jaw,
                    first_desk=self.first_desk,damage=self.damage_state,last=self.last_state,
                    samples=self.samples)


def lane(env,*a,**kw):
    r=prior.traced_lane(env,*a,**kw)
    if r["attempted"]:
        r["retention"]=env.retention()
    return r


def run_one(item,weights,split):
    mode="holdout" if split in ("replay","historical","holdout") else "dev"
    if split=="replay":
        plain=prior.run_one(item,weights,"replay")
    with patch.object(yaw.gap,"ApproachTrial",RetentionTrial),patch.object(yaw,"lane",lane):
        result=prior.compact(yaw.job(item,weights,mode))
    if split=="replay":
        stripped=strip(result);stripped["plain_exact"]=True
        if stripped!=plain:
            raise RuntimeError("retention observer changes v061 replay")
        result["plain_exact"]=True
    return result


def strip(row):
    return dict(row,lanes={k:{n:v for n,v in l.items() if n!="retention"} for k,l in row["lanes"].items()})


def chronology(l):
    r=l.get("retention",{})
    if not r or r["acquired"] is None:
        return {"armed":False}
    out={"armed":True}
    for k,v in r["loss"].items():
        x=v["confirmed"]
        out[k]=None if x is None else {n:x[n]["tick"] for n in ("onset","confirmation")}
    for k in ("first_jaw","first_desk","damage"):
        out[k]=None if r[k] is None else r[k]["tick"]
    return out


def summarize(rows,split):
    wanted={(c.name,s) for s in SEEDS[split] for c in yaw.old.CASES
            if split!="replay" or c.name=="left_near_square"}
    if len(rows)!=len(wanted) or {(r["case"],r["seed"]) for r in rows}!=wanted:
        raise ValueError("incomplete cohort")
    out={}
    for row in rows:
        d=out.setdefault(row["case"],{n:Counter() for n in ("baseline","extension","new_routes")})
        for n in ("baseline","extension"):
            l=row["lanes"][n];c=chronology(l)
            targets=[d[n]]
            if n=="extension" and row.get("extension") is not None and row.get("extension")!=row.get("baseline"):
                targets.append(d["new_routes"])
            for x in targets:
                x.update(n=1,attempted=l["attempted"],strict=l["strict_body_clean"],collision=bool(l.get("collision")),
                         damage=bool(l.get("damage")),armed=c["armed"])
                if c["armed"]:
                    x.update(either_loss=c["either"] is not None,both_loss=c["both"] is not None,
                             jaw_hit=c["first_jaw"] is not None)
                    if c["first_jaw"] is not None and c["both"] is not None:
                        x.update(both_onset_before_jaw=c["both"]["onset"]<c["first_jaw"],
                                 both_confirm_before_jaw=c["both"]["confirmation"]<c["first_jaw"])
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--read",type=Path,nargs="+")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.read:
        rows=[r for f in a.read for r in yaw.old.read(f)]
    else:
        with np.load(yaw.base.OUT/"actors.npz",allow_pickle=False) as f:
            fn=partial(run_one,weights=dict(f),split=a.split)
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(fn,[(c,s) for s in SEEDS[a.split] for c in yaw.old.CASES
                        if a.split!="replay" or c.name=="left_near_square"]))
        yaw.base.write_json(a.out/"rows.json",rows)
    yaw.base.write_json(a.out/"summary.json",summarize(rows,a.split))

if __name__=="__main__": main()
