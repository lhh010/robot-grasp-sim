"""Hold identical effort early, then test a time-only late place reduction."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from robot_grasp.so101 import mug_force_window as w
from robot_grasp.robots.continuous_control import decode

DEV=tuple(range(5621000,5621006))
TEST=tuple(range(5620100,5620112))
START=500
LEVELS={"hold44":(.44,.44),"late44":(.44,.42),
        "hold46":(.46,.46),"late46":(.46,.44)}
MUG=("rule","actor",*LEVELS)
BASIC=("rule","actor")


class LateTrial(w.WindowContinuous):
    def reset(self,seed,noisy=False):
        super().reset(seed,noisy)
        self.gate_step=None
        self.late_target=None

    def closing_effort(self,grip,i):
        if self.phase!="place" or i<START or self.late_target is None:
            return super().closing_effort(grip,i)
        old=self.late_target
        if self.gate_step is None:
            state=np.r_[self.d.qpos,self.d.qvel,self.d.ctrl,self.force,
                        self.control,self.normal_ema,self.slip_ema,self.last_gap]
            self.gate_step=dict(t=float(self.d.time),step=i,prefix=sha256(state.tobytes()).hexdigest(),
                                nominal_N=old,z=float(self.d.xpos[self.body,2]))
        return super().closing_effort(old,i)


def evaluate(job):
    split,item,seeds,source,local,yaw=job
    r=w.r
    env=LateTrial(r.ct.TARGET,item)
    rule=w.WindowTrial(r.ct.TARGET,item)
    rows=[]
    for seed in seeds:
        rule.reset(seed,True)
        list(rule.run(r.RULE))
        rows.append(dict(rule.record(),mode="rule",split=split))
        env.reset(seed,True)
        ob=env.observe()
        ctx=r.ct.context(r.ct.TARGET,item,ob["pick_xy_m"],ob["yaw_deg"])
        raw=r.ct.infer(ctx,{"source":source,"actor":local},"actor")
        a,_=r.yr.adjust(ctx,item,raw,yaw,source,local)
        for mode,(early,late) in {"actor":(None,None),**(LEVELS if item=="mug" else {})}.items():
            env.reset(seed,True)
            u=w.command(a,early)
            if late is not None:
                env.late_target=decode(w.command(a,late))[2]
            env.evaluate(u)
            rows.append(dict(env.record(),mode=mode,split=split,activation=env.gate_step))
    return rows


def summary(rows):
    want={(split,i,s,m) for split,items,seeds in (("dev",("mug",),DEV),("test",w.r.ct.ITEMS,TEST))
          for i in items for s in seeds for m in (MUG if i=="mug" else BASIC)}
    by={(x["split"],x["item"],x["seed"],x["mode"]):x for x in rows}
    if by.keys()!=want or len(rows)!=len(by):
        raise ValueError("Invalid replay grid")
    totals={}
    for split,item,seed,mode in sorted(want):
        x=by[split,item,seed,mode]
        a=by[split,item,seed,"actor"]
        if any(x[k]!=a[k] for k in ("start","yaw","pose_error_m_deg")):
            raise ValueError("Unequal paired observation")
        q=totals.setdefault(split,{}).setdefault(item,{}).setdefault(mode,Counter())
        act=x.get("activation")
        q.update(n=1,stock=x["success"],strict=bool(x["strict"]),damage="damage" in x["events"],
                 collision=x["collision"],both_off="both_off" in x["events"],activated=bool(act),
                 ik=x["reason"]=="IK")
        if mode in LEVELS:
            if x["action"]!=w.command(a["action"],LEVELS[mode][0]).tolist():
                raise ValueError("Early command changed")
        if not mode.startswith("late"):
            continue
        b=by[split,item,seed,"hold"+mode[-2:]]
        pre=b.get("activation")
        if bool(act)!=bool(pre) or (act and any(act[k]!=pre[k] for k in ("t","step","prefix","z"))):
            raise ValueError("Different physical prefix")
        if not act and x["events"]!=b["events"]:
            raise ValueError("Failure changed before the intervention")
        q.update(rescued=bool(x["strict"] and not b["strict"]),lost=bool(b["strict"] and not x["strict"]),
                 new_damage="damage" in x["events"] and "damage" not in b["events"],
                 new_collision=x["collision"] and not b["collision"])
    return totals


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.read:
        rows=w.read(args.read)
    else:
        argspec=w.r.inputs()
        jobs=[(split,i,seeds[j:j+3],*argspec) for split,items,seeds in
              (("dev",("mug",),DEV),("test",w.r.ct.ITEMS,TEST))
              for i in items for j in range(0,len(seeds),3)]
        rows=w.r.ct.flatten(evaluate,jobs,args.workers)
        w.r.ct.write_json(args.out/"rollouts.json",rows)
    w.r.ct.write_json(args.out/"summary.json",summary(rows))


if __name__=="__main__":
    main()
