"""Read-only contact streaks and first overload snapshots for SO-101 mug."""
import argparse
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import mug_force_window as w

TEST=tuple(range(5630100,5630124))
CORE=TEST[:12]
OLD=(5610105,5610110)
LEVELS={"actor":None,"floor44":.44,"floor46":.46}
PRE_RELEASE=("lift","carry","place")


class Streaks:
    def __init__(self):
        self.active=None
        self.rows=[]

    def close(self,reason):
        if self.active is not None:
            x=self.active
            x.update(end=reason,confirmed=x["steps"]>=10,
                     right_censored=reason in ("damage","episode_end"))
            self.rows.append(x)
            self.active=None

    def update(self,mask,state,damaged):
        if self.active is not None and self.active["mask"]!=mask:
            self.close("regained_bilateral" if mask==3 else "contact_transition")
        if mask!=3:
            if self.active is None:
                self.active=dict(mask=mask,first=state,last=state,steps=0)
            self.active["last"]=state
            self.active["steps"]+=1
        if damaged:
            self.close("damage")


def force_pairs(e):
    m,d=e.m,e.d
    desk=m.geom("desk").id
    fingers=e.arm.fingers
    total=np.zeros(len(fingers))
    contacts=[]
    desk_N=0.
    f=np.zeros(6)
    for j,c in enumerate(d.contact):
        a,b=map(int,c.geom)
        if b in e.parts:
            a,b=b,a
        bb=int(m.geom_bodyid[b])
        if a not in e.parts or (b!=desk and bb not in fingers):
            continue
        mj.mj_contactForce(m,d,j,f)
        force=float(f[0])
        if b==desk:
            lane="desk"
            desk_N+=force
        else:
            finger=fingers.index(bb)
            total[finger]+=force
            lane=f"finger_{finger}"
        contacts.append(dict(lane=lane,geom_ids=[a,b],geoms=[m.geom(k).name for k in (a,b)],
                             bodies=[m.body(m.geom_bodyid[k]).name for k in (a,b)],
                             normal_N=force))
    np.testing.assert_allclose(total,e.force,rtol=0.,atol=1e-12)
    return dict(contacts=contacts,desk_N=desk_N)


class Chronology:
    def reset(self,seed,noisy=False):
        super().reset(seed,noisy)
        self.short=Streaks()
        self.overload=None

    def measure(self):
        super().measure()
        if self.item!="mug":
            return
        forces=[float(v) for v in self.force]
        mask=int(forces[0]>.01)+2*int(forces[1]>.01)
        if "acquired" in self.events:
            if self.phase in PRE_RELEASE:
                self.short.update(mask,self.state(),self.damaged)
            elif self.phase=="release":
                self.short.close("intentional_release")
        if self.damaged and self.overload is None:
            self.overload=dict(self.state(),mask=mask,gap_m=float(self.arm.opening()),**force_pairs(self))

    def record(self):
        self.short.close("episode_end")
        return dict(super().record(),streaks=self.short.rows,overload=self.overload)


class Rule(Chronology,w.WindowTrial):
    pass


class Continuous(Chronology,w.WindowContinuous):
    pass


def category(r):
    hit=r["overload"]
    if hit is None:
        return None
    events=r["events"]
    loss=events.get("both_off",{}).get("onset")
    desk=events.get("desk_after_air")
    if loss and desk and loss["t"]<=desk["t"]<hit["t"]:
        return "post_drop"
    if hit["desk_N"]>.05 and hit["mask"]==3:
        return "supported_bilateral"
    if not desk and hit["desk_N"]<=.05 and hit["z"]>.075 and hit["mask"] in (1,2):
        return "airborne_unilateral"
    return "other_damage"


def evaluate(spec):
    split,item,seeds,source,local,yaw=spec
    r=w.r
    env=Continuous(r.ct.TARGET,item)
    rule=Rule(r.ct.TARGET,item)
    rows=[]
    for seed in seeds:
        rule.reset(seed,True)
        list(rule.run(r.RULE))
        rows.append(dict(rule.record(),split=split,mode="rule"))
        env.reset(seed,True)
        ob=env.observe()
        ctx=r.ct.context(r.ct.TARGET,item,ob["pick_xy_m"],ob["yaw_deg"])
        raw=r.ct.infer(ctx,{"source":source,"actor":local},"actor")
        a,_=r.yr.adjust(ctx,item,raw,yaw,source,local)
        for mode,floor in (LEVELS.items() if item=="mug" else (("actor",None),)):
            env.reset(seed,True)
            env.evaluate(w.command(a,floor))
            rows.append(dict(env.record(),split=split,mode=mode))
    return rows


def summary(rows):
    expected={(split,i,s,m) for split,items in (("fresh",w.r.ct.ITEMS),("old",("mug",)))
              for i in items for s in (OLD if split=="old" else TEST if i=="mug" else CORE)
              for m in (("rule",*LEVELS) if i=="mug" else ("rule","actor"))}
    by={(r["split"],r["item"],r["seed"],r["mode"]):r for r in rows}
    if expected!=by.keys() or len(rows)!=len(by):
        raise ValueError("Unexpected diagnostic grid")
    out={}
    for split,i,s,mode in sorted(expected):
        r,a=by[split,i,s,mode],by[split,i,s,"actor"]
        if any(r[k]!=a[k] for k in ("start","yaw","pose_error_m_deg")):
            raise ValueError("Fixture mismatch")
        if mode!="rule" and w.command(a["action"],LEVELS[mode]).tolist()!=r["action"]:
            raise ValueError("Controller mismatch")
        if i=="mug" and (("damage" in r["events"])!=(r["overload"] is not None)):
            raise ValueError("Damage missing trace")
        q=out.setdefault(split,{}).setdefault(i,{}).setdefault(mode,Counter())
        cls=category(r)
        q.update(n=1,stock=r["success"],strict=bool(r["strict"]),ik=r["reason"]=="IK",
                 collision=r["collision"],damage=r["reason"]=="damage",both_off="both_off" in r["events"],
                 short_one_at_damage=any(x["mask"] in (1,2) and x["end"]=="damage" and not x["confirmed"] for x in r["streaks"]))
        if cls:
            q[cls]+=1
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.read:
        rows=w.read(a.read)
    else:
        args=w.r.inputs()
        jobs=[("old","mug",OLD,*args)]
        for i in w.r.ct.ITEMS:
            ss=TEST if i=="mug" else CORE
            jobs.extend(("fresh",i,ss[j:j+3],*args) for j in range(0,len(ss),3))
        rows=w.r.ct.flatten(evaluate,jobs,a.workers)
        w.r.ct.write_json(a.out/"rollouts.json",rows)
    w.r.ct.write_json(a.out/"summary.json",summary(rows))


if __name__=="__main__":
    main()
