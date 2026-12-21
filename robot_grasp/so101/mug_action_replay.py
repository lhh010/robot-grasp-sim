"""Paired fixture replay with read-only traces of first stock failure events."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots import continuous_transfer as ct
from robot_grasp.robots import robot_bench as bench
from robot_grasp.so101 import yaw_residual as yr

ROOT = ct.ROOT / "experiments" / "so101_mug_action_replay"
DEV = tuple(range(5601000, 5601006))
TEST = tuple(range(5600100, 5600112))
RULE = .435
BASIC = ("rule", "zero", "probe")
MUG = (*BASIC, "actor", "swap_yaw", "swap_height", "swap_nominal", "swap_slip",
       "swap_geometry", "swap_effort", "actor_open", "probe_open", "rule_replay")


class EventMixin:
    def reset(self, seed, noisy=False):
        super().reset(seed, noisy)
        self.events = {}

    def state(self):
        p = self.d.xpos[self.body]
        return dict(stage=self.phase, t=round(float(self.d.time), 6),
                    z=round(float(p[2]), 6), upright_cos=round(float(self.d.xmat[self.body, 8]), 6),
                    finger_N=[round(float(v), 6) for v in self.force],
                    compression_mm=round(float(self.mm), 6))

    def measure(self):
        super().measure()
        if self.damaged and "damage" not in self.events:
            self.events["damage"] = dict(self.state(), max_N=float(self.load),
                force_limit_N=float(self.limit), compression_limit_mm=float(bench.MAX_MM),
                force_breach=bool(self.load > self.limit),
                compression_breach=bool(self.mm > bench.MAX_MM))
        collision = self.collision and "collision" not in self.events
        # Save first object-table contact after transport starts, not initial resting contact.
        table = self.phase in ("lift", "carry", "place", "release", "retreat") and "table" not in self.events
        if not collision and not table:
            return
        hits, rests = [], []
        for j,c in enumerate(self.d.contact):
            a,b = map(int,c.geom)
            if b in self.parts:
                a,b = b,a
            ba,bb = (int(self.m.geom_bodyid[k]) for k in (a,b))
            obj = a in self.parts
            illegal = ((bb not in self.arm.fingers and bb!=0) if obj else
                       self.m.body_weldid[ba] != self.m.body_weldid[bb])
            rest = table and obj and bb==0
            if (collision and illegal) or rest:
                wrench = np.zeros(6)
                mj.mj_contactForce(self.m,self.d,j,wrench)
                info = dict(geom=[self.m.geom(k).name for k in (a,b)],
                            body=[self.m.body(k).name for k in (ba,bb)],
                            normal_N=round(float(wrench[0]),6))
                if collision and illegal:
                    hits.append(info)
                if rest:
                    rests.append(info)
        if collision:
            if not hits:
                raise RuntimeError("Stock collision flag without matching contact")
            self.events["collision"] = dict(self.state(), hits=hits)
        if rests:
            self.events["table"] = dict(self.state(), hits=rests)


class TraceTrial(EventMixin, bench.Trial):
    pass


class TraceContinuous(EventMixin, ct.ContinuousTrial):
    pass


def swaps(a):
    a = np.asarray(a, dtype=float)
    modified = {}
    for key, ids in (("yaw",(0,)),("height",(1,)),("nominal",(2,)),("slip",(3,)),
                     ("geometry",(0,1)),("effort",(2,3))):
        alt = a.copy()
        alt[list(ids)] = 0.
        modified["swap_"+key] = (alt, True)
    return modified


def inputs():
    source = json.loads((ct.OUT/"source.json").read_text(encoding="utf-8"))
    x,y = ct.matrix(source, False)
    actor = json.loads((ROOT/"repeated_0.json").read_text(encoding="utf-8"))
    return ct.ridge(x,y,14.), np.asarray(actor["local"]), actor["yaw"]


def job(spec):
    split,item,seeds,source,local,yaw = spec
    trace = TraceContinuous(ct.TARGET,item)
    rule = TraceTrial(ct.TARGET,item)
    rows=[]
    for seed in seeds:
        rule.reset(seed,True)
        list(rule.run(RULE))
        rows.append(dict(rule.score,split=split,mode="rule",events=rule.events))
        trace.reset(seed,True)
        ob=trace.observe()
        ctx=ct.context(ct.TARGET,item,ob["pick_xy_m"],ob["yaw_deg"])
        zero=ct.infer(ctx,{"source":source},"zero")
        probe=np.zeros(4)
        variants={"zero":(zero,True),"probe":(probe,True)}
        if item=="mug":
            raw=ct.infer(ctx,{"source":source,"actor":local},"actor")
            adjusted,_=yr.adjust(ctx,item,raw,yaw,source,local)
            variants.update(actor=(adjusted,True),actor_open=(adjusted,False),
                            probe_open=(probe,False),rule_replay=(ct.DEFAULT,False))
            variants.update(swaps(adjusted))
        done={}
        for mode,(action,feedback) in variants.items():
            key=(tuple(action),feedback)
            if key not in done:
                trace.reset(seed,True)
                done[key]=dict(trace.evaluate(action,feedback=feedback),events=trace.events)
            rows.append(dict(done[key],split=split,mode=mode))
    print(split,item,seeds,flush=True)
    return rows


def validate(rows):
    want={(split,item,s,m) for split,items,seeds in
          (("dev",("mug",),DEV),("test",ct.ITEMS,TEST))
          for item in items for s in seeds for m in (MUG if item=="mug" else BASIC)}
    have={}
    scenes={}
    for r in rows:
        key=(r["split"],r["item"],r["seed"],r["mode"])
        obs=(r["start"],r["yaw"],r["pose_error_m_deg"])
        if r["robot"]!=ct.TARGET or key in have or scenes.setdefault(key[:3],obs)!=obs:
            raise ValueError("Duplicate or nonpaired observation")
        have[key]=r
        events=r["events"]
        if bool(r["collision"])!=("collision" in events) or (r["reason"]=="damage")!=("damage" in events):
            raise ValueError("Trace disagrees with stock flags")
    if have.keys()!=want:
        raise ValueError("Incomplete split or modes")
    for split,seeds in (("dev",DEV),("test",TEST)):
        for s in seeds:
            rows={m:have[split,"mug",s,m] for m in MUG}
            for stat in ("success","reason","stage","peak_N","collision","compression_mm","seconds"):
                if rows["rule"][stat]!=rows["rule_replay"][stat]:
                    raise ValueError("Fixed rule replay differs")
            if rows["rule"]["events"]!=rows["rule_replay"]["events"]:
                raise ValueError("Fixed rule event trace differs")
            for mode,(a,fb) in swaps(rows["actor"]["action"]).items():
                if a.tolist()!=rows[mode]["action"] or rows[mode]["feedback"]!=fb:
                    raise ValueError("Invalid paired swap")
    return have


def summarize(rows):
    have=validate(rows)
    counts={}
    for split in ("dev","test"):
        bymode={}
        for row in rows:
            if row["split"]!=split:
                continue
            bymode.setdefault((row["item"],row["mode"]),[]).append(row)
        out={}
        for (item,mode),seq in bymode.items():
            refmode="actor" if item=="mug" else "rule"
            ref=[have[split,item,r["seed"],refmode] for r in seq]
            out.setdefault(item,{})[mode]=dict(
                n=len(seq),passed=sum(r["success"] for r in seq),
                damage=sum("damage" in r["events"] for r in seq),
                collision=sum("collision" in r["events"] for r in seq),
                ik=sum(r["reason"]=="IK" for r in seq),
                rescued=[r["seed"] for r,b in zip(seq,ref) if r["success"] and not b["success"]],
                lost=[r["seed"] for r,b in zip(seq,ref) if b["success"] and not r["success"]],
                damage_stage=dict(Counter(r["events"]["damage"]["stage"] for r in seq if "damage" in r["events"])),
                collision_stage=dict(Counter(r["events"]["collision"]["stage"] for r in seq if "collision" in r["events"])))
        counts[split]=out
    return counts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--read",type=Path,help="recompute summary from JSON or JSON.gz, without physics")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.read:
        op=gzip.open if args.read.suffix==".gz" else open
        with op(args.read,"rt",encoding="utf-8") as f:
            rows=json.load(f)
    else:
        argspec=inputs()
        jobs=[(split,item,seeds[i:i+3],*argspec)
              for split,items,seeds in (("dev",("mug",),DEV),("test",ct.ITEMS,TEST))
              for item in items for i in range(0,len(seeds),3)]
        rows=ct.flatten(job,jobs,args.workers)
        validate(rows)
        ct.write_json(args.out/"rollouts.json",rows)
    ct.write_json(args.out/"summary.json",summarize(rows))


if __name__=="__main__":
    main()
