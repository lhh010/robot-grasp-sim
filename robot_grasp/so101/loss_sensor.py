"""Causal, paired sensor-stress test of alpha.11 loss-triggered jaw opening."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import early_open as early

late,f=early.late,early.f
SIZES={"dev":((36,33),(48,49)),
       "holdout":((30,26),(40,37),(43,42),(49,50),(54,56))}
SEEDS={"dev":range(6221000,6221002),"holdout":range(6220100,6220112)}
MASSES=(90,145,175,210)
CHANNELS=("clean","bias_pos","bias_neg","noise","delay","drop","burst","mixed")
MODES=("late","ideal","raw","median")
N=575


def channel_for(split,w,h,seed,mass):
    return CHANNELS[(SIZES[split].index((w,h))+SEEDS[split].index(seed)+MASSES.index(mass))%len(CHANNELS)]


def realization(args,channel):
    shape,w,h,seed,mass=args
    rng=np.random.default_rng([6221,w,h,seed,mass,0 if shape=="box" else 1])
    noise=rng.normal(0,.012,(N,2))
    keep=rng.random(N)>=.25
    burst=np.ones(N,bool)
    i=0
    while i<N:
        if rng.random()<.05:
            k=int(rng.integers(8,21))
            burst[i:i+k]=False
            i+=k
        else:
            i+=1
    if channel not in ("noise","mixed"): noise[:]=0.
    if channel not in ("drop","mixed"): keep[:]=True
    if channel in ("burst","mixed"): keep &= burst
    bias=.02 if channel in ("bias_pos","mixed") else -.02 if channel=="bias_neg" else 0.
    return dict(noise=noise,keep=keep,bias=bias,delay=20 if channel in ("delay","mixed") else 0)


def receive(forces,step,ch):
    """Source is one-based; no future, missing or zero-imputed sample."""
    source=step-ch["delay"]
    if source<1 or not ch["keep"][source-1]:
        return None
    if source>len(forces): raise ValueError("future source")
    value=np.maximum(0.,np.asarray(forces[source-1])+ch["noise"][source-1]+ch["bias"])
    return [source,value.tolist()]


class Detector:
    def __init__(self,mode):
        if mode not in ("raw","median"): raise ValueError("unknown detector")
        self.mode=mode
        self.recent=deque(maxlen=7)
        self.tail=deque(maxlen=50)
        self.streak=0
        self.last=None
        self.first=None
        self.boundary=False

    def update(self,step,packet):
        value=None if packet is None else packet[1]
        self.tail.append(value)
        if self.mode=="raw":
            good=value is not None and early.quiet(value)
            self.streak=self.streak+1 if step>=91 and good else 0
            self.boundary=len(self.tail)==50 and all(x is not None and early.quiet(x) for x in self.tail)
        else:
            # Missing frames never increase the counter, and only short gaps are tolerated.
            if self.last is not None and step-self.last>4:
                self.streak=0
            while self.recent and step-self.recent[0][0]>=12:
                self.recent.popleft()
            if value is not None:
                self.last=step
                self.recent.append((step,value))
                good=len(self.recent)>=5 and bool(np.all(np.median([v for _,v in self.recent],axis=0)<=.035))
                self.streak=self.streak+1 if step>=91 and good else 0
            self.boundary=value is not None and self.streak>=5
        if 95<=step<N and self.first is None and self.streak>=5 and packet is not None:
            self.first=step


def replay(forces,args,channel,mode):
    ch=realization(args,channel)
    detector=Detector(mode)
    packets=[]
    for step in range(1,len(forces)+1):
        packet=receive(forces[:step],step,ch)
        packets.append(packet)
        detector.update(step,packet)
    return detector.first,detector.boundary,packets


class Trial(early.Trial):
    def measure_grip(self,obs,paths,mode):
        self.mode_loss=mode
        self.detector=Detector(mode) if mode in ("raw","median") else None
        self.ch=realization(self.args,self.loss_channel)
        self.packets=[]
        self.all_prefixes=[]
        self.current_forces=[]
        self.drop_step=None
        run=super().measure_grip(obs,paths,mode!="late")
        run.update(channel=self.loss_channel,mode_loss=mode,received=self.packets,
                   prefixes=self.all_prefixes,trigger_source= self.drop_step)
        return run

    def sample_control(self,phase):
        sample=super().sample_control(phase)
        if phase=="lift":
            self.current_forces.append(sample[0].tolist())
            step=len(self.current_forces)
            packet=receive(self.current_forces,step,self.ch) if self.detector else [step,sample[0].tolist()]
            self.packets.append(packet)
            if self.detector: self.detector.update(step,packet)
        return sample

    def should_stop(self):
        if self.detector:
            return self.open_now or self.detector.boundary
        return super().should_stop()

    def contact_sample(self,phase):
        sample=late.Trial.contact_sample(self,phase)
        if phase=="lift":
            self.trace_forces.append(sample[0].tolist())
            n=len(self.trace_forces)
            self.all_prefixes.append(self.prefix_digest.hexdigest())
            if self.first is None:
                fire=self.detector.first==n if self.detector else (
                       95<=n<self.lift_end and all(map(early.quiet,self.trace_forces[-5:])))
                if fire:
                    self.first=dict(step=n,prefix=self.prefix_digest.hexdigest())
                    self.drop_step=self.packets[-1][0]
                    self.open_now=self.early
        return sample


def simulate(args):
    split,shape,w,h,seed,mass,channel=args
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
    trial=Trial("so101",item)
    trial.models=f.s.frozen()
    trial.args=physical
    trial.loss_channel=channel
    arm=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=MODES)
    runs=arm["values"].get(key,[])
    if runs:
        # Save exact common-prefix checkpoints at each actual decision, not every step.
        checkpoints=sorted({x["first"]["step"] for x in runs if x["first"]}|{N})
        for x in runs:
            x["prefixes"]={str(j):x["prefixes"][j-1] for j in checkpoints}
    return dict(args=list(args),model=f.s.DIGEST,depth=obs["depth_sha256"],
                path=arm.get("path_hash"),status=arm["status"],runs=runs)


def safe(x):
    return bool(x["stop"] and not x["collision"] and x["released"] and x["gap"]>=.05
                and len(x["rest"])==50 and all(load>.1 and speed<=.01 for load,speed in x["rest"]))


def verify(row):
    split,shape,w,h,seed,mass,channel=row["args"]
    assert channel==channel_for(split,w,h,seed,mass) and row["model"]==f.s.DIGEST
    if row["status"]!="admitted":
        assert not row["runs"]
        return None
    assert row["path"] and len(row["runs"])==4
    baseline,ideal,raw,median=row["runs"]
    physical=(shape,w,h,seed,mass)
    firsts=[]
    for mode,x in zip(MODES,row["runs"]):
        assert x["mode_loss"]==mode and x["mass"]==mass/1000 and x["channel"]==channel
        assert len(x["forces"])==N and x["forces"][-50:]==x["boundary"]["forces"]
        assert bool(x["contacts_bad"])==x["collision"]
        if mode in ("late","ideal"):
            n=early.trigger(x["forces"])
            stop=late.empty(x["boundary"]["forces"]) or (mode=="ideal" and n is not None)
            packets=[[j,v] for j,v in enumerate(x["forces"],1)]
        else:
            n,boundary,packets=replay(x["forces"],physical,channel,mode)
            stop=n is not None or boundary
        assert x["received"]==packets
        assert (x["first"] or {}).get("step")==n and x["stop"]==stop
        assert x["trigger_source"]==(packets[n-1][0] if n else None)
        if n: assert x["first"]["prefix"]==x["prefixes"][str(n)]
        assert not (x["stop"] and x["success"])
        assert x["decisions"]==baseline["decisions"] and x["switch"]==baseline["switch"] and x["inertia"]==baseline["inertia"]
        firsts.append(n)
    for mode,x,n in zip(MODES[1:],row["runs"][1:],firsts[1:]):
        k=n or N
        assert x["prefixes"][str(k)]==baseline["prefixes"][str(k)]
        assert x["forces"][:k]==baseline["forces"][:k]
        if not n and x["stop"]==baseline["stop"]:
            assert x["trajectory"]==baseline["trajectory"]
    if channel=="clean":
        assert ideal["trajectory"]==raw["trajectory"] and ideal["stop"]==raw["stop"]
    failed=baseline["boundary"]["rise"]<.01 and baseline["boundary"]["desk"]>.1
    return dict(failed=bool(failed),modes={
        mode:dict(stop=x["stop"],early=n is not None and mode!="late",trigger=n,
                  missed=bool(failed and not x["stop"]),false_stop=bool(x["stop"] and not failed),
                  success=x["success"],lost=bool(baseline["success"] and not x["success"]),
                  collision=x["collision"],new_collision=bool(x["collision"] and not baseline["collision"]),
                  safe=safe(x),unsafe_exit=bool(x["stop"] and not safe(x)),peak_N=x["peak"],xy_mm=x["xy_mm"],
                  missing=sum(p is None for p in x["received"]))
        for mode,x,n in zip(MODES,row["runs"],firsts)})


def jobs(split):
    return [(split,shape,w,h,seed,mass,channel_for(split,w,h,seed,mass))
            for shape in f.s.SHAPES for w,h in SIZES[split] for seed in SEEDS[split] for mass in MASSES]


def shard(job):
    split,shape,i,j,out=job
    w,h=SIZES[split][i]
    rows=[simulate((split,shape,w,h,seed,mass,channel_for(split,w,h,seed,mass)))
          for seed in SEEDS[split][j:j+2] for mass in MASSES]
    path=out/shape/f"{i}-{j:02}.json.gz"
    path.write_bytes(gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print(split,shape,i,j,"complete",flush=True)


def collect(split,out,workers):
    tasks=[]
    for shape in f.s.SHAPES:
        (out/shape).mkdir(parents=True,exist_ok=True)
        tasks.extend((split,shape,i,j,out) for i in range(len(SIZES[split])) for j in range(0,len(SEEDS[split]),2))
    with ProcessPoolExecutor(workers) as pool: list(pool.map(shard,tasks))


def aggregate(rows):
    valid=[x for _,x in rows if x is not None]
    result=dict(n=len(rows),reject=len(rows)-len(valid),failed=sum(x["failed"] for x in valid))
    if not valid: return result
    result["modes"]={}
    for m in MODES:
        cells=[x["modes"][m] for x in valid]
        stats={k:sum(int(c[k]) for c in cells) for k in ("stop","early","missed","false_stop","success","lost","collision","new_collision","safe","unsafe_exit","missing")}
        steps=[c["trigger"] for c in cells if c["early"]]
        result["modes"][m]=dict(**stats,peak_N=max(c["peak_N"] for c in cells),
                                 mean_xy_mm=float(np.mean([c["xy_mm"] for c in cells])),
                                 trigger_min=min(steps,default=None),trigger_max=max(steps,default=None))
    paired={}
    for old,new in (("ideal","raw"),("raw","median"),("ideal","median")):
        counts={}
        for k in ("success","stop","missed","false_stop","lost","collision","safe","unsafe_exit"):
            counts[k+"_new"]=sum(x["modes"][new][k] and not x["modes"][old][k] for x in valid)
            counts[k+"_removed"]=sum(x["modes"][old][k] and not x["modes"][new][k] for x in valid)
        paired[old+"_to_"+new]=counts
    result["paired"]=paired
    return result


def summarize(folder,split):
    rows=[r for shape in f.s.SHAPES for path in sorted((folder/shape).glob("*.json.gz")) for r in json.loads(gzip.decompress(path.read_bytes()))]
    keys=[tuple(x["args"]) for x in rows]
    assert len(keys)==len(set(keys))==len(jobs(split)) and set(keys)==set(jobs(split))
    checks=[(r["args"],verify(r)) for r in rows]
    return dict(all=aggregate(checks),by_shape_mass={f"{s}_{m}":aggregate([(a,x) for a,x in checks if a[1]==s and a[-2]==m]) for s in f.s.SHAPES for m in MASSES},
                by_channel={k:aggregate([(a,x) for a,x in checks if a[-1]==k]) for k in CHANNELS},
                by_mass_channel={f"{m}_{k}":aggregate([(a,x) for a,x in checks if a[-2]==m and a[-1]==k]) for m in MASSES for k in CHANNELS},
                model=f.s.DIGEST,actual=sum(len(r["runs"]) for r in rows))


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
