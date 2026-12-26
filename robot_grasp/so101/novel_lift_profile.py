"""Same-duration lift smoothing: a closed-loop physical comparison, not a default."""
import argparse
from collections import Counter, deque
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import novel_height_factorial as h

DIMS={"dev":((54,23,17),(50,25,18),(58,27,19),(63,32,22)),
      "holdout":((55,24,18),(49,26,20),(57,28,19),(62,30,22),(67,36,25))}
SEEDS={"dev":tuple(range(5971000,5971004)),"holdout":tuple(range(5970100,5970112))}
MODES=("baseline","blend","quintic")
DT=h.pick.bench.DT
WINDOW=10
EARLY=round(.2/DT)
EARLY_COLUMNS=("step","solve_s","phase","jaw_l_N","jaw_r_N","desk_N","gap_m",
               "tcp_x_m","tcp_y_m","tcp_z_m","hand_obj_x_m","hand_obj_y_m","hand_obj_z_m",
               "bottom_m","rise_m")
STAGES=("approach","lower","close","lift","carry","place","release","retreat")


def curve(t,mode):
    t=np.asarray(t)
    c=t*t*(3-2*t)
    if mode=="baseline":
        return c
    q=t*t*t*(10-15*t+6*t*t)
    if mode=="blend":
        return (c+q)/2
    if mode=="quintic":
        return q
    raise ValueError(mode)


class ProfileTrial(h.FactorTrial):
    mode="baseline"

    def plan(self):
        # Leave every other stage and the stock control path untouched.
        progress=None if self.mode=="baseline" else lambda t:curve(t,self.mode)
        return h.a.ActionTrial.plan(self,lift_progress=progress)

    def execute(self,paths):
        self.close_tail=deque(maxlen=EARLY)
        self.lift_early=[]
        self.lift_steps=0
        self.pre_lift=hashlib.sha256()
        self.pre_lift_complete=False
        self.prev_tcp=self.prev_velocity=None
        self.motion={}
        self.acq_count=self.off_count=self.pre_loss_count=0
        self.acquired=self.off_support=self.pre_loss=None
        self.max_rise_before_confirmation=0.
        self.scored_before=False
        result=super().execute(paths)
        self.audit.update(early_columns=EARLY_COLUMNS,close_tail=list(self.close_tail),
                          lift_early=self.lift_early,pre_lift_prefix=self.pre_lift.hexdigest(),
                          pre_lift_complete=self.pre_lift_complete,actual_tcp_extrema=self.motion,
                          acquired=self.acquired,off_support=self.off_support,pre_scored_loss=self.pre_loss,
                          max_rise_before_confirmation_m=self.max_rise_before_confirmation)
        self.audit["paths"]={}
        for phase,q in paths:
            actual=q[1:]+self.arm.lead*np.diff(q,axis=0)/DT
            # Derivatives inside each reference/target phase, not physical measurements.
            def peaks(z):
                v=np.diff(z,axis=0)/DT
                acc=np.diff(v,axis=0)/DT
                return [float(np.max(np.abs(v))),float(np.max(np.abs(acc)))]
            self.audit["paths"][phase]=dict(steps=len(q)-1,sha256=hashlib.sha256(np.asarray(q,dtype="<f8").tobytes()).hexdigest(),
                                            reference_joint_peak=peaks(q),target_joint_peak=peaks(actual))
        return result

    def contact_sample(self,phase):
        f,desk,bad=super().contact_sample(phase)
        d=self.d
        hand=self.arm.hand
        tcp=d.xpos[hand]+d.xmat[hand].reshape(3,3)@self.arm.tcp
        # Derived position and solver-contact values share the solve clock.
        rise=float(d.xpos[self.body,2])-self.initial_z
        row=[self.idx,float(self.pre[0]),phase,*map(float,f),float(desk),
             float(sum(self.pre[1])),*map(float,tcp),*self.detail["row"][18:21],
             h.bottom_z(d.geom_xpos[self.object_geom,2],d.geom_xmat[self.object_geom],
                        self.m.geom_size[self.object_geom]),rise]
        if phase=="close":
            self.close_tail.append(row)
        if phase=="lift":
            if self.lift_steps<EARLY:
                self.lift_early.append(row)
            self.lift_steps+=1
        if phase in ("approach","lower","close"):
            self.pre_lift.update(bytes.fromhex(h.pick.support.state_digest(d.qpos,d.qvel,d.ctrl)))
        elif phase=="lift":
            self.pre_lift_complete=True
        v=None if self.prev_tcp is None else (tcp-self.prev_tcp)/DT
        acc=None if v is None or self.prev_velocity is None else (v-self.prev_velocity)/DT
        keys=[phase]
        if phase=="lift":
            keys.append("lift_early" if self.lift_steps<=EARLY else "lift_later")
        for key in keys:
            ext=self.motion.setdefault(key,[0.,0.])
            if v is not None:
                ext[0]=max(ext[0],float(np.linalg.norm(v)))
            if acc is not None:
                ext[1]=max(ext[1],float(np.linalg.norm(acc)))
        self.prev_tcp=tcp.copy()
        self.prev_velocity=v
        # Separate pre-scoring diagnostics from the incumbent strict lift and loss scorer.
        if phase in ("close","lift","carry") and min(f)>.01:
            self.acq_count+=1
            if self.acq_count==WINDOW and self.acquired is None:
                self.acquired=row
        else:
            self.acq_count=0
        if phase in ("lift","carry") and rise>=.002 and min(f)>.01 and desk<.01:
            self.off_count+=1
            if self.off_count==WINDOW and self.off_support is None:
                self.off_support=row
        else:
            self.off_count=0
        if not self.scored_before:
            self.max_rise_before_confirmation=max(self.max_rise_before_confirmation,rise)
        if (not self.lift_seen and self.off_support is not None and phase in ("lift","carry","place")
                and max(f)<=.01):
            self.pre_loss_count+=1
            if self.pre_loss_count==WINDOW and self.pre_loss is None:
                self.pre_loss=row
        else:
            self.pre_loss_count=0
        self.scored_before=self.lift_seen
        return f,desk,bad


def fixtures(split):
    return tuple(h.vision.Fixture(f"{split}_{i}","box",dims) for i,dims in enumerate(DIMS[split]))


def run(split,indices,out):
    out.mkdir(parents=True,exist_ok=True)
    for index in indices:
        item=fixtures(split)[index]
        m=h.vision.scene(item)
        h.pick.physics(m,m.geom("desk").id,m.geom("shape").id)
        d=mj.MjData(m)
        e=ProfileTrial(item)
        batch=[]
        with mj.Renderer(m,height=h.vision.PIXELS,width=h.vision.PIXELS) as renderer:
            for seed in SEEDS[split]:
                obs=h.pick.observed_fixture(item,seed,m,d,renderer)
                pair=h.heights(obs["candidate"])["baseline"]
                values={}
                for mode in MODES:
                    e.mode=mode
                    values[mode]=h.pack(e,h.trial(e,obs,pair))
                batch.append(dict(input=obs,values=values))
        validate(batch,split,(index,))
        for j in range(0,len(batch),2):
            (out/f"{item.key}-{j:02}.json.gz").write_bytes(gzip.compress(json.dumps(batch[j:j+2],sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
        print(split,item.key,"complete",flush=True)


def validate(rows,split,indices=None):
    if indices is None:
        indices=range(len(DIMS[split]))
    expected={(fixtures(split)[i].key,s):DIMS[split][i] for i in indices for s in SEEDS[split]}
    assert len(rows)==len(expected) and {(c["input"]["identity"],c["input"]["seed"]) for c in rows}==set(expected)
    for c in rows:
        key=(c["input"]["identity"],c["input"]["seed"])
        assert tuple(c["input"]["dimensions_mm"])==expected[key]
        assert set(c["values"])==set(MODES)
        v=c["values"]
        assert len({x["result"]["initial_hash"] for x in v.values()})==1
        paths={}
        prefix=None
        for mode,x in v.items():
            r=x["result"]
            assert (r["identity"],r["seed"])==key and r["nominal_grip_N"]==h.GRIP
            if r["status"]!="executed":
                assert not r["success"] and x["audit"] is None
                continue
            a=x["audit"]
            assert (r["pick_tcp_m"],r["place_release_tcp_m"])==h.heights(c["input"]["candidate"])["baseline"]
            assert r["success"]==bool(r["lift"] and r["release"]["released"] and r["placement"] and not r["collision"])
            assert r["placement"]==h.pick.support.placement(r["settle"],r["release"]["released"])
            assert a["pre_lift_complete"] and len(a["close_tail"])==len(a["lift_early"])==EARLY
            assert a["duration_s"]==a["duration_s"] and abs(a["duration_s"]-8.81)<1e-8
            assert tuple(a["early_columns"])==EARLY_COLUMNS
            assert all(row[2]=="close" for row in a["close_tail"])
            assert all(row[2]=="lift" for row in a["lift_early"])
            assert a["close_tail"][-1][0]+1==a["lift_early"][0][0]
            assert set(a["paths"])==set(STAGES)
            for stage,p in a["paths"].items():
                if stage!="lift":
                    assert paths.setdefault(stage,p)==p
                else:
                    assert p["steps"]==round(1.15/DT)
            if prefix is None:
                prefix=(a["pre_lift_prefix"],a["close_tail"])
            assert prefix==(a["pre_lift_prefix"],a["close_tail"])
            assert (not r["lift"]) or a["off_support"] is not None


def no_lift(x):
    if x["audit"] is None:
        return "rejected"
    if x["result"]["lift"]:
        return "scored_lift"
    a=x["audit"]
    if a["acquired"] is None:
        return "acquisition_unconfirmed"
    if a["off_support"] is None:
        return "off_support_unconfirmed"
    if a["pre_scored_loss"] is not None:
        return "below_threshold_loss"
    return "lift_unconfirmed_other"


def flags(x):
    return dict(h.labels(x),no_scored_lift=x["audit"] is not None and not x["result"]["lift"])


def compare(rows,old,new):
    pairs=[(flags(c["values"][old]),flags(c["values"][new])) for c in rows]
    return {k:dict(new=sum(y[k] and not x[k] for x,y in pairs),
                   removed=sum(x[k] and not y[k] for x,y in pairs)) for k in pairs[0][0]}


def qualifies(delta):
    return delta["strict"]["new"]>0 and not delta["strict"]["removed"] and not any(v["new"] for k,v in delta.items() if k!="strict")


def stats(values):
    out=h.metrics(values)
    ex=[x for x in values if x["audit"] is not None]
    out["lift_categories"]=dict(Counter(no_lift(x) for x in values))
    out["max_rise_range_mm"]=[float(min(x["result"]["peak_rise_m"] for x in ex)*1000),
                             float(max(x["result"]["peak_rise_m"] for x in ex)*1000)] if ex else None
    out["no_lift_rise_mm"]=[float(x["result"]["peak_rise_m"]*1000) for x in ex if not x["result"]["lift"]]
    # Max across assigned executed lanes, explicitly distinguish early from later.
    out["actual_tcp_peak"]={k:[max(x["audit"]["actual_tcp_extrema"][k][i] for x in ex) for i in range(2)]
                           for k in (*STAGES,"lift_early","lift_later")} if ex else {}
    out["lift_joint_reference_peak"]=[max(x["audit"]["paths"]["lift"]["reference_joint_peak"][i] for x in ex) for i in range(2)] if ex else None
    out["lift_joint_target_peak"]=[max(x["audit"]["paths"]["lift"]["target_joint_peak"][i] for x in ex) for i in range(2)] if ex else None
    return out


def describe(rows):
    return dict(n=len(rows),assigned=len(rows)*len(MODES),
                executed=sum(x["audit"] is not None for c in rows for x in c["values"].values()),
                hindsight_success=sum(any(x["result"]["success"] for x in c["values"].values()) for c in rows),
                totals={m:stats([c["values"][m] for c in rows]) for m in MODES},
                contrasts={m:compare(rows,"baseline",m) for m in MODES[1:]},
                admission_disagreement={m:sum((c["values"]["baseline"]["audit"] is None)!=(c["values"][m]["audit"] is None) for c in rows) for m in MODES[1:]})


def summarize(rows,split):
    validate(rows,split)
    out=describe(rows)
    choices=[m for m in MODES[1:] if qualifies(out["contrasts"][m])]
    selected=max(choices,key=lambda m:(out["contrasts"][m]["strict"]["new"],out["contrasts"][m]["collision"]["removed"],-MODES.index(m))) if choices else None
    out.update(split=split,selected=selected if split=="dev" else None,
               by_identity={i.key:describe([c for c in rows if c["input"]["identity"]==i.key]) for i in fixtures(split)},
               by_seed={str(s):describe([c for c in rows if c["input"]["seed"]==s]) for s in SEEDS[split]})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=tuple(DIMS),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--indices",nargs="+",type=int)
    p.add_argument("--read",type=Path)
    ns=p.parse_args()
    if ns.read:
        ns.out.mkdir(parents=True,exist_ok=True)
        (ns.out/"summary.json").write_text(json.dumps(summarize(h.load(ns.read),ns.split),sort_keys=True,indent=2)+"\n")
    else:
        run(ns.split,ns.indices if ns.indices is not None else range(len(DIMS[ns.split])),ns.out)

if __name__=="__main__":
    main()
