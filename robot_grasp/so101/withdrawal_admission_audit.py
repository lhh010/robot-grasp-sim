"""R5 observer-only causal admission masks and physical release attribution."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import guarded_withdrawal as g

v,c,f,l=g.v,g.c,g.f,g.l
SIZES={"dev":((39,41),(50,49)),"holdout":((38,36),(44,45),(49,47),(53,55),(58,59))}
SEEDS={"dev":range(6291000,6291004),"holdout":range(6290100,6290112)}
MASSES=g.MASSES
MODES=("control","observe")
GATES=("elapsed","history","net_speed","instant_speed","opening","budget","packet_count","packet_force","packet_gap")
PHYSICAL=31
BUDGET=32
PACKETS=448
ALL=511

def mask(elapsed,history,net_speed,speed,opening,budget,packets):
    two=len(packets)>=2
    checks=(elapsed>=100,history==21,net_speed is not None and net_speed<=.025,
            speed<=.25,opening>=.06,budget>=400,two,
            two and all(max(p["force"])<=.055 for p in packets[-2:]),
            two and all(p["gap_mm"]>=58 for p in packets[-2:]))
    return sum(1<<i for i,passed in enumerate(checks) if passed)

def decision(bits):
    if bits&PHYSICAL!=PHYSICAL:return None
    if not bits&BUDGET:return "time_budget"
    if bits&PACKETS==PACKETS:return "plan"
    return None

def extend(intervals,step,bits):
    if intervals and intervals[-1][2]==bits and intervals[-1][1]+1==step:
        intervals[-1][1]=step
    else:intervals.append([step,step,bits])

def interval_summary(intervals):
    result={}
    for name,region in (("within_budget",True),("late",False)):
        windows=[(a,b,m) for a,b,m in intervals if bool(m&BUDGET)==region]
        counts=Counter()
        max_full=0
        first=None
        for a,b,m in windows:
            n=b-a+1
            counts["steps"]+=n
            for i,k in enumerate(GATES):counts[k]+=n*bool(m&(1<<i))
            counts["physical"]+=n*(m&PHYSICAL==PHYSICAL)
            counts["packets"]+=n*(m&PACKETS==PACKETS)
            counts["physical_and_packets"]+=n*(m&(PHYSICAL|PACKETS)==PHYSICAL|PACKETS)
            # Group all packet predicates when computing one-gate-near windows.
            required=PHYSICAL|PACKETS
            for i,k in enumerate(GATES[:5]):
                other=required^(1<<i)
                counts["only_missing_"+k]+=n*(m&other==other and not m&(1<<i))
            counts["only_missing_packets"]+=n*(m&PHYSICAL==PHYSICAL and m&PACKETS!=PACKETS)
            if m&(PHYSICAL|PACKETS)==PHYSICAL|PACKETS:
                max_full=max(max_full,n)
                if first is None:first=a
        result[name]=dict(counts,first_full_step=first,longest_full_steps=max_full)
    return result

class Trial(g.Trial):
    def measure_grip(self,obs,paths,mode):
        self.observe_admission=mode=="observe"
        self.audit=dict(intervals=[],pre=[],post=[],release=None,terminal=None)
        self.previous_mask=None
        self.last_post=None
        r=super().measure_grip(obs,paths,"withdraw")
        if self.observe_admission:
            if self.last_post is not None:
                self.audit["terminal"]=dict(sample=self.last_post,separation_m=self.separation())
            r["admission_audit"]=self.audit
        return r

    def maybe_plan(self,n):
        if self.observe_admission and self.abort is not None and self.withdraw["attempt"] is None:
            age=n-self.abort["step"]
            history=len(self.joint_history)
            net=float(np.linalg.norm(self.joint_history[-1]-self.joint_history[0])/.04) if history==21 else None
            speed=float(np.linalg.norm(self.d.qvel[:self.arm.n]))
            opening=self.arm.opening()
            budget=self.planned["retreat"]-n
            packets=g.recent(self.det_carry,self.trace,n-1,self.abort["step"])
            bits=mask(age,history,net,speed,opening,budget,packets)
            extend(self.audit["intervals"],n,bits)
            if bits!=self.previous_mask or (n-1)%10==0 or decision(bits) is not None:
                self.audit["pre"].append(dict(step=n,mask=bits,age=age,history=history,net_speed=net,
                    speed=speed,opening_m=opening,budget=budget,packets=packets[-2:]))
            self.previous_mask=bits
        return super().maybe_plan(n)

    def contact_sample(self,phase):
        forces,desk,bad=super().contact_sample(phase)
        if self.observe_admission and self.abort is not None:
            d=self.d;arm=self.arm
            post=[self.steps,phase,float(arm.opening()),d.qpos[arm.jaws].tolist(),
                  d.qvel[arm.jaws].tolist(),d.ctrl[arm.n:].tolist(),forces.tolist(),float(desk),
                  float(d.xpos[self.body,2]-self.initial_z),bool(bad)]
            self.last_post=post
            if (self.steps-1)%10==0 or self.steps==self.abort["step"] or self.steps==self.planned["release"]:
                self.audit["post"].append(post)
            if phase=="release" and self.steps==self.planned["release"]:
                self.audit["release"]=dict(sample=post,separation_m=self.separation())
        return forces,desk,bad

def simulate(args):
    split,shape,w,h,seed,mass=args
    item=f.vision.Fixture("stop_0",shape,(w,w,h));key="90g_mu1.0"
    model,data=f.live.begin(item,key)
    body=model.geom_bodyid[model.geom("shape").id]
    model.body_inertia[body]*=mass/90;model.body_mass[body]=mass/1000;mj.mj_setConst(model,data)
    with mj.Renderer(model,height=f.vision.PIXELS,width=f.vision.PIXELS) as rr:
        obs,exposures,_=f.live.observe(item,seed,0,"clean",model,data,rr)
    frames,_=f.a.frames_of(obs,exposures,"clean",0)
    _,old=f.a.observe_plan(frames)
    plan,reason=f.fresh(old,frames[old["frame"]])
    if reason!="complete" or plan["frame"]!=0:
        # Preserve fixed clean-frame requirement and denominator; no arm motion.
        # A failed perception gate is a rejection in BOTH lanes, not a crash.
        return dict(args=list(args),status="clean_observation_reject",path=None,
                    depth=f.a.sha(frames[old["frame"]]),model=f.s.DIGEST,rule=g.RULE,runs=[],
                    observation_reject=dict(reason=reason,frame=old["frame"]))
    obs.update(candidate=plan["candidate"],observation=f.vision.propose(plan["image"]),depth_sha256=f.a.sha(plan["image"]))
    trial=Trial("so101",item)
    trial.models=f.s.frozen();trial.args=tuple(args[1:]);trial.scene_args=args;trial.rule=g.RULE;trial.loss_channel="mixed"
    arm=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=MODES)
    runs=arm["values"].get(key,[])
    for r in runs:
        n=(r["first"] or {}).get("step")
        checkpoints=sorted({l.N}|({n} if n else set()))
        r["prefixes"]={str(k):r["prefixes"][k-1] for k in checkpoints}
    return dict(args=list(args),status=arm["status"],path=arm.get("path_hash"),depth=obs["depth_sha256"],
                model=f.s.DIGEST,rule=g.RULE,runs=runs)

def jobs(split):
    return [(split,shape,w,h,seed,mass) for shape in c.ARMS for w,h in SIZES[split] for seed in SEEDS[split] for mass in MASSES]
def shard(task):
    split,shape,i,j,out=task
    w,h=SIZES[split][i]
    rows=[simulate((split,shape,w,h,seed,mass)) for seed in SEEDS[split][j:j+2] for mass in MASSES]
    for row in rows:verify(row)
    p=out/shape/f"{i}-{j:02}.json.xz";tmp=p.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(c.canonical(rows),preset=4));tmp.replace(p)
    print(split,shape,i,j,"complete",flush=True)
def load(out,split):
    rows=[r for shape in c.ARMS for p in sorted((out/shape).glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    keys=[tuple(r["args"]) for r in rows]
    assert len(keys)==len(set(keys))==len(jobs(split)) and set(keys)==set(jobs(split))
    for r in rows:verify(r)
    return rows
def collect(split,out,workers):
    tasks=[]
    for shape in c.ARMS:
        (out/shape).mkdir(parents=True,exist_ok=True)
        for i in range(len(SIZES[split])):
            for j in range(0,len(SEEDS[split]),2):
                p=out/shape/f"{i}-{j:02}.json.xz"
                if p.exists():
                    rows=json.loads(lzma.decompress(p.read_bytes()));assert len(rows)==12
                    for r in rows:verify(r)
                    continue
                tasks.append((split,shape,i,j,out))
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:list(pool.map(shard,tasks))

POST_COLUMNS=("step","phase","opening_m","jaw_qpos_rad_or_m","jaw_qvel_rad_or_m_s","jaw_ctrl",
              "normal_N","desk_N","rise_m","bad_contact")

def verify(row):
    if row["status"]!="admitted":
        assert not row["runs"]
        if row["status"]=="clean_observation_reject":
            p=row["observation_reject"]
            assert p["reason"]!="complete" or p["frame"]!=0
        return
    assert len(row["runs"])==2 and row["path"] and row["model"]==f.s.DIGEST
    a,b=row["runs"]
    z=b["admission_audit"]
    assert c.canonical(a)==c.canonical({k:x for k,x in b.items() if k!="admission_audit"}),"observer changed original"
    w=b["withdrawal"];i=b["intervention"];abort=i["abort"]
    alarm=i["alarm"].copy()
    if alarm["first"]:alarm["first"]={k:x for k,x in alarm["first"].items() if k!="prefix"}
    assert v.replay(b["telemetry"],row["args"],g.RULE,i["planned"])==alarm
    if abort is None:
        assert not z["intervals"] and not z["pre"] and not z["post"] and z["terminal"] is None
        return
    intervals=z["intervals"]
    assert intervals and intervals[0][0]==abort["step"]+1
    assert intervals[-1][1]==(w["attempt"] or b["steps"])
    assert all(x[1]+1==y[0] and x[2]!=y[2] for x,y in zip(intervals,intervals[1:]))
    first=next(((a,decision(m)) for a,b,m in intervals if decision(m)),None)
    assert first is None if w["attempt"] is None else first==(w["attempt"],"time_budget" if w["status"]=="time_budget" else "plan")
    # Independent source recheck from archived causal trace, not the stored packet list.
    det=v.Detector(row["args"],g.RULE)
    trace=b["telemetry"]["trace"]
    for p in z["pre"]:
        assert p["age"]==p["step"]-abort["step"]
        assert p["budget"]==i["planned"]["retreat"]-p["step"]
        received=g.recent(det,[x for x in trace if x[0]<p["step"]],p["step"]-1,abort["step"])[-2:]
        assert p["packets"]==received
        assert p["mask"]==mask(p["age"],p["history"],p["net_speed"],p["speed"],
                              p["opening_m"],p["budget"],received)
        assert any(a<=p["step"]<=b and m==p["mask"] for a,b,m in intervals)
    assert z["post"]
    assert z["terminal"]["sample"][0]==b["steps"]
    assert z["terminal"]["separation_m"]==b["gap"]
    release=z["release"]
    assert release is not None and release["sample"][0]==i["planned"]["release"]
    assert f.p.pick.separated(release["separation_m"],sum(release["sample"][6]))==b["released"]

def describe(rows):
    n=Counter();status=Counter();unsafe_status=Counter();unsafe_flags=Counter();gates=Counter();cases=[]
    for row in rows:
        if not row["runs"]:
            n["reject"]+=1
            status[row["status"]]+=1
            if row["status"]=="clean_observation_reject":
                n["observation_reject_"+row["observation_reject"]["reason"]]+=1
            continue
        a,b=row["runs"];z=b["admission_audit"];w=b["withdrawal"]
        status[w["status"]]+=1
        aborted=b["intervention"]["abort"] is not None
        safe=v.safe(b)
        for k,x in dict(strict=b["success"],collision=b["collision"],high=b["peak"]>2,
                        release_failure=not b["released"],abort=aborted,safe=safe,
                        unsafe=aborted and not safe,exact_pair=True).items():n[k]+=int(x)
        if not aborted:continue
        rel=z["release"];term=z["terminal"]
        flags=dict(collision=b["collision"],unreleased=not b["released"],short_clearance=b["gap"]<.05,
                   not_rest=(len(b["rest"])!=50 or not all(load>.1 and speed<=.01 for load,speed in b["rest"])))
        if not safe:
            unsafe_status[w["status"]]+=1
            unsafe_flags.update(k for k,x in flags.items() if x)
        if w["status"] not in ("no_eligible_window","time_budget") and safe:continue
        ss=interval_summary(z["intervals"]);early=ss["within_budget"]
        if w["status"] in ("no_eligible_window","time_budget"):
            tags=[k for k in GATES if not early.get(k)]
            gates.update("never_"+k for k in tags)
            for k in ("physical","packets","physical_and_packets"):
                gates["never_"+k]+=int(not early.get(k))
            gates["window_cases"]+=1
            gates["unreleased"]+=int(not b["released"])
            gates["release_aperture_lt60"]+=int(rel["sample"][2]<.06)
            gates["release_distance_le1"]+=int(rel["separation_m"]<=.001)
            gates["release_load_ge01"]+=int(sum(rel["sample"][6])>=.01)
            gates["release_aperture_ge60_unreleased"]+=int(rel["sample"][2]>=.06 and not b["released"])
        cases.append(dict(args=row["args"],status=w["status"],safe=safe,flags=flags,peak_N=b["peak"],
            alarm=b["intervention"]["abort"]["step"],attempt=w["attempt"],gate_windows=ss,release=rel,terminal=term,
            max_sampled_opening_mm=1000*max(p[2] for p in z["post"]),max_sampled_normal_N=max(max(p[6]) for p in z["post"])))
    return dict(n=len(rows),counts=dict(n),status=dict(status),unsafe_status=dict(unsafe_status),
                unsafe_flags=dict(unsafe_flags),window_cases=dict(gates),cases=cases)

def summarize(rows):
    result=describe(rows)
    cases=result.pop("cases")
    groups={}
    for shape in c.ARMS:
        for mass in MASSES:
            x=describe([r for r in rows if r["args"][1]==shape and r["args"][-1]==mass])
            x.pop("cases");groups[f"{shape}_{mass}"]=x
    return dict(all=result,by_shape_mass=groups,actual=sum(len(r["runs"]) for r in rows),
                post_columns=POST_COLUMNS,gates=GATES,rule=g.RULE),cases

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SIZES,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--read",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not a.read:collect(a.split,a.out,a.workers)
    rows=load(a.read or a.out,a.split)
    summary,cases=summarize(rows)
    f.live.m.write(a.out/"summary.json",summary)
    f.live.m.write(a.out/"cases.json",cases)

if __name__=="__main__":main()
