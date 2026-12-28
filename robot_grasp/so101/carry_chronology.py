"""Matched telemetry-only extension of alpha.12 for critical-load carry/place."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import loss_sensor as l
from robot_grasp.robots.shear_boost import pad_shear

f=l.f
SIZES={"dev":((34,35),(47,46)),
       "holdout":((32,30),(38,39),(45,45),(50,53),(53,55))}
SEEDS={"dev":range(6231000,6231002),"holdout":range(6230100,6230112)}
MASSES=(90,135,145,155,175,210)
ARMS=f.s.SHAPES
PHASES=("approach","lower","close","lift","carry","place","release","retreat")
MONITOR=("carry","place")
SIGNALS=("bilateral","unilateral","gap","any")
CHANNELS=("clean","mixed")
COLS=("step","phase","left_N","right_N","shear_N","gap_mm","desk_N","rise_mm","rel_x_mm","rel_y_mm","rel_z_mm","jaw_collision")
STRIDE=10


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def jaw_bad(bad):
    return any(set(x["bodies"])=={"jaw_l","jaw_r"} for x in bad)


class TraceTrial(l.Trial):
    def measure_grip(self,obs,paths,mode):
        self.trace_enabled=mode=="trace"
        self.trace=[]
        self.events={}
        self.phase_end={}
        self.lift_rel=None
        self.low_streak=0
        self.current_phase=None
        run=super().measure_grip(obs,paths,"median")
        if self.trace_enabled:
            run["telemetry"]=dict(trace=self.trace,events=self.events,phase_end=self.phase_end,
                                  columns=COLS)
        return run

    def mark(self,name,phase,step):
        self.events.setdefault(name,dict(phase=phase,step=step))

    def contact_sample(self,phase):
        forces,desk,bad=super().contact_sample(phase)
        if not self.trace_enabled:
            return forces,desk,bad
        d=self.d
        step=self.steps
        self.phase_end[phase]=step
        rel=d.xmat[self.arm.hand].reshape(3,3).T@(d.xpos[self.body]-d.xpos[self.arm.hand])
        if phase=="lift":
            self.lift_rel=rel.copy()
        if phase!=self.current_phase:
            self.current_phase=phase
            # Quiet evidence may span carry->place (continuous holding command).
            if phase not in MONITOR: self.low_streak=0
        collision=jaw_bad(bad)
        if collision: self.mark("jaw_collision",phase,step)
        if max(forces)>2.: self.mark("high_load",phase,step)
        if phase in MONITOR:
            self.low_streak=self.low_streak+1 if max(forces)<=.01 else 0
            if self.low_streak==5: self.mark("bilateral_loss5",phase,step)
            if self.lift_rel is not None and np.linalg.norm(rel-self.lift_rel)>=.005:
                self.mark("relative_move5mm",phase,step)
        if (step-1)%STRIDE==0:
            self.trace.append([step,phase,round(float(forces[0]),6),round(float(forces[1]),6),
                round(float(pad_shear(self.m,d,self.pad)),6),round(float(self.arm.opening())*1000,3),
                round(float(desk),6),round((float(d.xpos[self.body,2])-self.initial_z)*1000,3),
                *[round(float(v)*1000,3) for v in rel],bool(collision)])
        return forces,desk,bad


def simulate(args):
    split,shape,w,h,seed,mass=args
    physical=(shape,w,h,seed,mass)
    item=f.vision.Fixture("stop_0",shape,(w,w,h))
    key="90g_mu1.0"
    model,data=f.live.begin(item,key)
    body=model.geom_bodyid[model.geom("shape").id]
    model.body_inertia[body]*=mass/90
    model.body_mass[body]=mass/1000
    mj.mj_setConst(model,data)
    with mj.Renderer(model,height=f.vision.PIXELS,width=f.vision.PIXELS) as rr:
        obs,exposures,_=f.live.observe(item,seed,0,"clean",model,data,rr)
    frames,_=f.a.frames_of(obs,exposures,"clean",0)
    _,old=f.a.observe_plan(frames)
    plan,reason=f.fresh(old,frames[old["frame"]])
    if reason!="complete" or plan["frame"]!=0: raise ValueError("unexpected clean observation")
    obs.update(candidate=plan["candidate"],observation=f.vision.propose(plan["image"]),
               depth_sha256=f.a.sha(plan["image"]))
    trial=TraceTrial("so101",item)
    trial.models=f.s.frozen()
    trial.args=physical
    trial.loss_channel="mixed"
    arm=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=("base","trace"))
    runs=arm["values"].get(key,[])
    row=dict(args=list(args),model=f.s.DIGEST,depth=obs["depth_sha256"],path=arm.get("path_hash"),
             status=arm["status"],run=None,baseline_sha=None)
    if runs:
        base,trace=runs
        telemetry=trace.pop("telemetry")
        if base!=trace: raise ValueError("telemetry changed physical run")
        checkpoints=sorted({x["first"]["step"] for x in runs if x["first"]}|{l.N})
        for x in runs:
            x["prefixes"]={str(j):x["prefixes"][j-1] for j in checkpoints}
        row.update(run=trace,baseline_sha=digest(base),telemetry=telemetry)
    return row


def shadow_channel(args,n,mode):
    if mode=="clean":
        return np.ones(n,bool),np.zeros((n,2)),np.zeros(n),0
    _,shape,w,h,seed,mass=args
    rng=np.random.default_rng([6232,w,h,seed,mass,0 if shape=="box" else 1])
    normal=rng.normal(0,.012,(n,2))+.02
    gap=rng.normal(0,.25,n)
    keep=rng.random(n)>=.25
    i=0
    while i<n:
        if rng.random()<.04:
            k=int(rng.integers(3,7))
            keep[i:i+k]=False
            i+=k
        else:
            i+=1
    return keep,normal,gap,2


def alarm(trace,phase_end,args,mode):
    keep,noise,bias_gap,delay=shadow_channel(args,len(trace),mode)
    counts=dict.fromkeys(SIGNALS[:-1],0)
    first=dict.fromkeys(SIGNALS)
    lift=[]
    ref=None
    started=False
    received=0
    for i,row in enumerate(trace):
        source=i-delay
        arrived=source>=0 and keep[source]
        if arrived:
            received+=1
            packet=trace[source]
            normal=np.maximum(0.,np.asarray(packet[2:4])+noise[source])
            measured_gap=packet[5]+bias_gap[source]
            if packet[1]=="lift" and packet[0]>phase_end["lift"]-50:
                lift.append(measured_gap)
        if row[1] not in MONITOR:
            continue
        if not started:
            started=True
            if len(lift)>=2:
                ref=float(np.median(lift[-5:]))
        if not arrived:
            counts=dict.fromkeys(counts,0)
            continue
        # Delayed lift-phase packets cannot be a current carry observation.
        if packet[1] not in MONITOR:
            counts=dict.fromkeys(counts,0)
            continue
        rules=dict(bilateral=max(normal)<=.035,
                   unilateral=min(normal)<=.035 and max(normal)>=.15,
                   gap=ref is not None and measured_gap<=ref-3.)
        for name,active in rules.items():
            counts[name]=counts[name]+1 if active else 0
            threshold=2 if name=="gap" else 3
            if counts[name]>=threshold and first[name] is None:
                first[name]=dict(step=row[0],source_step=packet[0],phase=row[1])
                if first["any"] is None: first["any"]=first[name].copy()
    return dict(first=first,reference_gap_mm=ref,received=received,missing=len(trace)-received)


def packets_match(actual, archived):
    """Keep delivery and source indices exact. Allow one ULP of force rounding."""
    if len(actual)!=len(archived):
        return False
    for a,b in zip(actual,archived):
        if a==b:
            continue
        if a is None or b is None or a[0]!=b[0] or len(a[1])!=2 or len(b[1])!=2:
            return False
        for x,y in zip(a[1],b[1]):
            if not (np.isfinite(y) and np.nextafter(x,-np.inf)<=y<=np.nextafter(x,np.inf)):
                return False
    return True


def verify(row):
    if row["model"]!=f.s.DIGEST: raise ValueError("model hash mismatch")
    if row["status"]!="admitted":
        assert row["run"] is None and row["baseline_sha"] is None
        return None
    run=row["run"]
    assert row["baseline_sha"]==digest(run) and row["path"]
    assert run["mass"]==row["args"][-1]/1000 and run["mode_loss"]=="median" and run["channel"]=="mixed"
    assert bool(run["contacts_bad"])==run["collision"]
    assert len(run["forces"])==l.N
    physical=tuple(row["args"][1:])
    n,boundary,packets=l.replay(run["forces"],physical,"mixed","median")
    assert packets_match(packets,run["received"]) and (run["first"] or {}).get("step")==n
    assert run["stop"]==(n is not None or boundary)
    telemetry=row["telemetry"]
    assert tuple(telemetry["columns"])==COLS
    trace=telemetry["trace"]
    ends=telemetry["phase_end"]
    assert ends["retreat"]==run["steps"]
    assert [r[0] for r in trace]==list(range(1,run["steps"]+1,STRIDE))
    assert all(len(r)==len(COLS) and np.isfinite(r[2:11]).all() and r[2]>=0 and r[3]>=0 for r in trace)
    phase_order=[k for k in PHASES if k in ends]
    assert list(sorted(ends,key=ends.get))==phase_order
    for r in trace:
        expected=next(k for k in phase_order if r[0]<=ends[k])
        assert r[1]==expected
    events=telemetry["events"]
    for x in events.values():
        prev=max((v for v in ends.values() if v<ends[x["phase"]]),default=0)
        assert prev<x["step"]<=ends[x["phase"]]
    assert ("jaw_collision" in events)==jaw_bad(run["contacts_bad"])
    assert ("high_load" in events)==(run["peak"]>2)
    # Contact logs store the first occurrence of each collision geom pair.
    offsets={k:max((v for v in ends.values() if v<ends[k]),default=0) for k in ends}
    times=[offsets[x["phase"]]+x["step"]+1 for x in run["contacts_bad"] if jaw_bad([x])]
    if times: assert events["jaw_collision"]["step"]==min(times)
    return dict(success=run["success"],collision=run["collision"],high=run["peak"]>2,
                peak=run["peak"],release_failure=not run["released"],stop=run["stop"],safe=l.safe(run),
                events=events,alarms={m:alarm(trace,ends,row["args"],m) for m in CHANNELS})


def jobs(split):
    return [(split,shape,w,h,seed,mass) for shape in ARMS for w,h in SIZES[split] for seed in SEEDS[split] for mass in MASSES]


def shard(task):
    split,shape,i,j,out=task
    w,h=SIZES[split][i]
    rows=[simulate((split,shape,w,h,seed,mass)) for seed in SEEDS[split][j:j+2] for mass in MASSES]
    (out/shape/f"{i}-{j:02}.json.gz").write_bytes(gzip.compress(canonical(rows),mtime=0))
    print(split,shape,i,j,"complete",flush=True)


def collect(split,out,workers):
    tasks=[]
    for shape in ARMS:
        (out/shape).mkdir(parents=True,exist_ok=True)
        tasks.extend((split,shape,i,j,out) for i in range(len(SIZES[split])) for j in range(0,len(SEEDS[split]),2))
    with ProcessPoolExecutor(workers) as pool: list(pool.map(shard,tasks))


def describe(rows):
    valid=[x for _,x in rows if x is not None]
    out=dict(n=len(rows),reject=len(rows)-len(valid))
    if not valid: return out
    out.update({k:sum(x[k] for x in valid) for k in ("success","collision","high","release_failure","stop","safe")})
    out["peak_N"]=max(x["peak"] for x in valid)
    out["by_event"]={}
    for event in ("jaw_collision","high_load","bilateral_loss5","relative_move5mm"):
        g=[x for x in valid if event in x["events"]]
        out["by_event"][event]=dict(n=len(g),phases=Counter(x["events"][event]["phase"] for x in g))
    out["lead"]={}
    for mode in CHANNELS:
        out["lead"][mode]={}
        for signal in SIGNALS:
            alarms=[(x,x["alarms"][mode]["first"][signal]) for x in valid]
            a=dict(alarms=sum(t is not None for _,t in alarms),false_on_strict=sum(x["success"] and t is not None for x,t in alarms),
                   no_reference=sum(x["alarms"][mode]["reference_gap_mm"] is None for x,_ in alarms))
            for event in ("jaw_collision","high_load"):
                g=[(x,t) for x,t in alarms if event in x["events"]]
                lead=[2*(x["events"][event]["step"]-t["step"]) for x,t in g if t is not None]
                a[event]=dict(n=len(g),no_alarm=sum(t is None for _,t in g),before=sum(v>0 for v in lead),
                              at_least100ms=sum(v>=100 for v in lead),at_or_after=sum(v<=0 for v in lead),
                              min_ms=min(lead,default=None),median_ms=float(np.median(lead)) if lead else None,
                              max_ms=max(lead,default=None))
            out["lead"][mode][signal]=a
    out["truth_before_collision"]={}
    for event in ("bilateral_loss5","relative_move5mm","high_load"):
        g=[x for x in valid if "jaw_collision" in x["events"]]
        lead=[2*(x["events"]["jaw_collision"]["step"]-x["events"][event]["step"]) for x in g if event in x["events"]]
        out["truth_before_collision"][event]=dict(n=len(g),observed=len(lead),before=sum(v>0 for v in lead),
                            at_least100ms=sum(v>=100 for v in lead),median_ms=float(np.median(lead)) if lead else None)
    return out


def summarize(out,split):
    records=[row for shape in ARMS for path in sorted((out/shape).glob("*.json.gz"))
             for row in json.loads(gzip.decompress(path.read_bytes()))]
    keys=[tuple(x["args"]) for x in records]
    assert len(keys)==len(set(keys))==len(jobs(split)) and set(keys)==set(jobs(split))
    checks=[(r["args"],verify(r)) for r in records]
    return dict(all=describe(checks),by_mass={str(m):describe([(a,x) for a,x in checks if a[-1]==m]) for m in MASSES},
                by_shape_mass={f"{s}_{m}":describe([(a,x) for a,x in checks if a[1]==s and a[-1]==m]) for s in ARMS for m in MASSES},
                actual=2*sum(r["run"] is not None for r in records),model=f.s.DIGEST)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SIZES,required=True)
    p.add_argument("--out",type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--collect",action="store_true")
    g.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.collect: collect(a.split,a.out,a.workers)
    f.live.m.write(a.out/"summary.json",summarize(a.read or a.out,a.split))


if __name__=="__main__":
    main()
