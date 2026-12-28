"""Causal carry/place abort experiment on new physical cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import lzma
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import carry_chronology as c

f,l=c.f,c.l
SIZES={"dev":((35,36),(46,48)),"holdout":((33,31),(39,40),(44,43),(51,52),(52,56))}
SEEDS={"dev":range(6241000,6241004),"holdout":range(6240100,6240112)}
MASSES=c.MASSES
RULES=("original","union","grace","agree","carry","phase")
MODES=("base","stop","open","both")
HORIZON=500


def channel(args):
    _,shape,w,h,seed,mass=args
    rng=np.random.default_rng([6242,w,h,seed,mass,0 if shape=="box" else 1])
    normal=rng.normal(0,.012,(HORIZON,2))+.02
    gap=rng.normal(0,.25,HORIZON)
    keep=rng.random(HORIZON)>=.25
    i=0
    while i<HORIZON:
        if rng.random()<.04:
            k=int(rng.integers(3,7))
            keep[i:i+k]=False
            i+=k
        else: i+=1
    return keep,normal,gap


class Detector:
    def __init__(self,args,rule):
        if rule not in RULES: raise ValueError(rule)
        self.rule=rule
        self.keep,self.noise,self.gap=channel(args)
        self.lift=[]
        self.ref=None
        self.started=None
        self.frozen=None
        self.count=[0,0,0]
        self.first=None
        self.received=0

    def update(self,trace,lift_end,place_end):
        i=len(trace)-1
        if i>=HORIZON: raise ValueError("channel horizon exceeded")
        row=trace[-1]
        j=i-2
        packet=trace[j] if j>=0 and self.keep[j] else None
        if packet is not None:
            self.received+=1
            force=np.maximum(0.,np.asarray(packet[2:4])+self.noise[j])
            gap=packet[5]+self.gap[j]
            if packet[1]=="lift" and lift_end is not None and packet[0]>lift_end-50:
                self.lift.append(gap)
        if row[1] not in c.MONITOR:
            self.count=[0,0,0]
            return
        if self.started is None: self.started=i
        if self.frozen is None and i-self.started>=(0 if self.rule in ("original","union") else 2):
            self.frozen=row[0]
            if len(self.lift)>=2: self.ref=float(np.median(self.lift[-5:]))
        if packet is None or packet[1] not in c.MONITOR:
            self.count=[0,0,0]
            return
        conditions=(max(force)<=.035,self.ref is not None and gap<=self.ref-3,
                    min(force)<=.035 and max(force)>=.15)
        self.count=[n+1 if v else 0 for n,v in zip(self.count,conditions)]
        b,g,u=(n>=k for n,k in zip(self.count,(3,2,3)))
        fire=(b or g or u) if self.rule=="original" else (b and g) if self.rule=="agree" else (b or g)
        if self.rule=="carry" and row[1]!="carry": fire=False
        if self.rule=="phase" and row[1]=="place":
            fire=b and row[0]<=place_end-50
        if fire and self.first is None:
            self.first=dict(step=row[0],source_step=packet[0],phase=row[1],source_phase=packet[1],
                            signals=[b,g,u],force_N=force.tolist(),gap_mm=float(gap))

    def summary(self):
        return dict(first=self.first,reference_gap_mm=self.ref,reference_step=self.frozen,received=self.received)


def replay(telemetry,args,rule,planned):
    d=Detector(args,rule)
    trace=telemetry["trace"]
    for i in range(len(trace)):
        d.update(trace[:i+1],planned.get("lift"),planned.get("place"))
    return d.summary()


class Trial(c.TraceTrial):
    def measure_grip(self,obs,paths,mode):
        self.mode_intervention=mode
        self.det_carry=Detector(self.scene_args,self.rule)
        self.planned={}
        n=0
        for phase,p in paths:
            n+=len(p)-1
            self.planned[phase]=n
        self.abort=None
        self.command={}
        self.response={}
        self.prefix_carry=hashlib.sha256()
        self.arm_travel=0.
        run=super().measure_grip(obs,paths,"trace")
        run["intervention"]=dict(mode=mode,rule=self.rule,planned=self.planned,alarm=self.det_carry.summary(),
            abort=self.abort,command=self.command,response=self.response,arm_travel_rad=self.arm_travel)
        run["nominal_success"]=run["success"]
        if self.abort is not None: run["success"]=False
        return run

    def execute(self,paths):
        original=self.arm.step
        def capture(q,qd,effort):
            n=self.steps+1
            planned_arm=q+self.arm.lead*qd
            planned_jaw=float(np.clip(effort,-1.2,2.))
            if self.abort is not None:
                if self.mode_intervention in ("stop","both"):
                    q,qd=self.hold,np.zeros_like(q)
                if self.mode_intervention in ("open","both"):
                    prior=float(self.d.ctrl[self.arm.n])
                    desired=float(np.clip(150*(f.p.pick.OPEN-self.arm.opening()),-1.2,2.))
                    effort=prior+float(np.clip(desired-prior,-.05,.05))
            original(q,qd,effort)
            if self.abort is not None:
                if "arm" not in self.command and not np.array_equal(self.d.ctrl[:self.arm.n],planned_arm):
                    self.command["arm"]=dict(step=n,actual=self.d.ctrl[:self.arm.n].tolist(),planned=planned_arm.tolist())
                if "jaw" not in self.command and self.d.ctrl[self.arm.n]!=planned_jaw:
                    self.command["jaw"]=dict(step=n,actual=float(self.d.ctrl[self.arm.n]),planned=planned_jaw)
                cur=self.d.qpos[:self.arm.n].copy()
                self.arm_travel+=float(np.linalg.norm(cur-self.last_joint))
                self.last_joint=cur
                if "gap" not in self.response and self.arm.opening()>=self.abort["gap_m"]+.001:
                    self.response["gap"]=n
                v=float(np.linalg.norm(self.d.qvel[:self.arm.n]))
                if "slow" not in self.response and self.abort["speed_rad_s"]>1e-6 and v<=.5*self.abort["speed_rad_s"]:
                    self.response["slow"]=n
        self.arm.step=capture
        try: return super().execute(paths)
        finally: self.arm.step=original

    def sample_control(self,phase):
        if self.abort is not None and self.mode_intervention in ("open","both"):
            return f.p.PhysicalTrial.contact_sample(self,phase)
        return super().sample_control(phase)

    def contact_sample(self,phase):
        x=super().contact_sample(phase)
        if self.det_carry.first is None:
            self.prefix_carry.update(bytes.fromhex(f.p.pick.support.state_digest(self.d.qpos,self.d.qvel,self.d.ctrl)))
        if (self.steps-1)%c.STRIDE==0:
            self.det_carry.update(self.trace,self.planned["lift"],self.planned["place"])
            if self.det_carry.first is not None and self.det_carry.first["step"]==self.steps:
                self.det_carry.first["prefix"]=self.prefix_carry.hexdigest()
                if self.mode_intervention!="base":
                    self.hold=self.d.qpos[:self.arm.n].copy()
                    self.last_joint=self.hold.copy()
                    self.abort=dict(step=self.steps,gap_m=self.arm.opening(),speed_rad_s=float(np.linalg.norm(self.d.qvel[:self.arm.n])),
                                    joint_target=self.hold.tolist())
        return x


def simulate(args,rule,modes):
    split,shape,w,h,seed,mass=args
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
    obs.update(candidate=plan["candidate"],observation=f.vision.propose(plan["image"]),depth_sha256=f.a.sha(plan["image"]))
    trial=Trial("so101",item)
    trial.models=f.s.frozen()
    trial.args=tuple(args[1:])
    trial.scene_args=args
    trial.rule=rule
    trial.loss_channel="mixed"
    arm=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=modes)
    runs=arm["values"].get(key,[])
    for r in runs:
        n=(r["first"] or {}).get("step")
        checkpoints=sorted({l.N}|({n} if n else set()))
        r["prefixes"]={str(k):r["prefixes"][k-1] for k in checkpoints}
    return dict(args=list(args),status=arm["status"],path=arm.get("path_hash"),depth=obs["depth_sha256"],
                model=f.s.DIGEST,rule=rule,runs=runs)


def jobs(split):
    return [(split,shape,w,h,seed,mass) for shape in c.ARMS for w,h in SIZES[split] for seed in SEEDS[split] for mass in MASSES]


def shard(task):
    split,shape,i,j,out,rule,modes=task
    w,h=SIZES[split][i]
    rows=[simulate((split,shape,w,h,seed,mass),rule,modes) for seed in SEEDS[split][j:j+2] for mass in MASSES]
    (out/shape/f"{i}-{j:02}.json.xz").write_bytes(lzma.compress(c.canonical(rows),preset=4))
    print(split,shape,i,j,"complete",flush=True)


def collect(split,out,rule,modes,workers):
    tasks=[]
    for shape in c.ARMS:
        (out/shape).mkdir(parents=True,exist_ok=True)
        tasks.extend((split,shape,i,j,out,rule,modes) for i in range(len(SIZES[split])) for j in range(0,len(SEEDS[split]),2))
    with ProcessPoolExecutor(workers) as pool: list(pool.map(shard,tasks))


def load(out,split):
    rows=[r for s in c.ARMS for p in sorted((out/s).glob("*.json.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    keys=[tuple(r["args"]) for r in rows]
    assert len(keys)==len(set(keys))==len(jobs(split)) and set(keys)==set(jobs(split))
    return rows


def score_rules(rows):
    out={}
    for rule in RULES:
        n=Counter()
        for row in rows:
            if not row["runs"]: continue
            b=row["runs"][0]
            a=replay(b["telemetry"],row["args"],rule,b["intervention"]["planned"])
            t=a["first"]
            n["carry"]+=int("carry" in b["telemetry"]["phase_end"])
            n["missing_reference"]+=int("carry" in b["telemetry"]["phase_end"] and a["reference_gap_mm"] is None)
            n["alarms"]+=int(t is not None)
            n["false"]+=int(b["success"] and t is not None)
            event=b["telemetry"]["events"].get("jaw_collision")
            if event:
                n["collision"]+=1
                n["timely"]+=int(t is not None and event["step"]-t["step"]>=50)
                n["before"]+=int(t is not None and event["step"]>t["step"])
        out[rule]=dict(n)
    winner=min(RULES,key=lambda r:(out[r].get("false",0),-out[r].get("timely",0),-out[r].get("before",0),RULES.index(r)))
    return dict(rules=out,selected=winner)


def verify(row,modes):
    assert row["model"]==f.s.DIGEST
    if row["status"]!="admitted":
        assert not row["runs"]
        return
    runs=row["runs"]
    assert len(runs)==len(modes) and row["path"]
    b=runs[0]
    for mode,r in zip(modes,runs):
        info=r["intervention"]
        assert info["mode"]==mode and info["rule"]==row["rule"]
        expected=replay(r["telemetry"],row["args"],row["rule"],info["planned"])
        actual=info["alarm"].copy()
        if actual["first"]:
            actual["first"]={k:v for k,v in actual["first"].items() if k!="prefix"}
        assert expected==actual
        assert r["mass"]==row["args"][-1]/1000
        assert r["steps"]==b["steps"] and r["boundary"]==b["boundary"] and r["forces"]==b["forces"]
        assert r["first"]==b["first"] and r["prefixes"]==b["prefixes"] and r["decisions"]==b["decisions"]
        assert r["collision"]==bool(r["contacts_bad"])
        assert info["alarm"]["first"]==b["intervention"]["alarm"]["first"]
        aborted=info["abort"] is not None
        assert aborted==(mode!="base" and actual["first"] is not None)
        if aborted:
            assert info["abort"]["step"]==actual["first"]["step"] and not r["success"]
            assert all(v["step"]>info["abort"]["step"] for v in info["command"].values())
            assert all(v>info["abort"]["step"] for v in info["response"].values())
        elif mode!="base":
            assert r["trajectory"]==b["trajectory"] and r["nominal_success"]==b["nominal_success"]
        assert mode!="base" or r["success"]==r["nominal_success"]


def safe(r):
    return bool(r["intervention"]["abort"] is not None and not r["collision"] and r["released"] and
                r["gap"]>=.05 and len(r["rest"])==50 and all(load>.1 and speed<=.01 for load,speed in r["rest"]))


def describe(rows,modes):
    out={}
    for i,mode in enumerate(modes):
        n=Counter();peak=0.; leads=[];jaw_delays=[];arm_delays=[];gap_delays=[];slow_delays=[]
        for row in rows:
            if not row["runs"]: n["reject"]+=1; continue
            b,r=row["runs"][0],row["runs"][i]
            a=r["intervention"];t=a["alarm"]["first"]; abort=a["abort"] is not None
            for k,v in dict(strict=r["success"],nominal=r["nominal_success"],lost=b["success"] and not r["success"],
                collision=r["collision"],new_collision=r["collision"] and not b["collision"],avoided_collision=b["collision"] and not r["collision"],
                high=r["peak"]>2,new_high=r["peak"]>2 and b["peak"]<=2,
                release_failure=not r["released"],new_release_failure=b["released"] and not r["released"],
                lift_stop=r["stop"],lift_safe=l.safe(r),alarm=t is not None,abort=abort,safe=safe(r),
                unsafe=abort and not safe(r),false_alarm=t is not None and b["success"]).items(): n[k]+=int(v)
            if t: n["alarm_"+t["phase"]]+=1
            peak=max(peak,r["peak"])
            event=b["telemetry"]["events"].get("jaw_collision")
            if t and event: leads.append(2*(event["step"]-t["step"]))
            if abort:
                for key,ls in (("arm",arm_delays),("jaw",jaw_delays)):
                    if key in a["command"]: ls.append(2*(a["command"][key]["step"]-t["step"]))
                for key,ls in (("gap",gap_delays),("slow",slow_delays)):
                    if key in a["response"]: ls.append(2*(a["response"][key]-t["step"]))
        list_summary=lambda x:dict(n=len(x),min=min(x,default=None),median=float(np.median(x)) if x else None,max=max(x,default=None))
        out[mode]=dict(n=len(rows),**n,peak_N=peak,baseline_collision_lead_ms=list_summary(leads),
                       arm_changed_ms=list_summary(arm_delays),jaw_changed_ms=list_summary(jaw_delays),
                       gap_plus1mm_ms=list_summary(gap_delays),arm_half_speed_ms=list_summary(slow_delays))
    return out


def summarize(rows,modes):
    for r in rows: verify(r,modes)
    return dict(all=describe(rows,modes),by_mass={str(m):describe([r for r in rows if r["args"][-1]==m],modes) for m in MASSES},
                by_shape_mass={f"{s}_{m}":describe([r for r in rows if r["args"][1]==s and r["args"][-1]==m],modes) for s in c.ARMS for m in MASSES},
                actual=sum(len(r["runs"]) for r in rows),rule=rows[0]["rule"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SIZES,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);p.add_argument("--calibrate",action="store_true")
    p.add_argument("--frozen",type=Path);p.add_argument("--read",type=Path)
    a=p.parse_args()
    if a.calibrate and a.split!="dev": p.error("only dev calibration")
    if not a.calibrate and not a.frozen: p.error("frozen dev rule required")
    rule="original" if a.calibrate else json.loads(a.frozen.read_bytes())["selected"]
    modes=("base",) if a.calibrate else MODES
    a.out.mkdir(parents=True,exist_ok=True)
    if not a.read: collect(a.split,a.out,rule,modes,a.workers)
    rows=load(a.read or a.out,a.split)
    f.live.m.write(a.out/"summary.json",summarize(rows,modes))
    if a.calibrate: f.live.m.write(a.out/"selection.json",score_rules(rows))


if __name__=="__main__":
    main()
