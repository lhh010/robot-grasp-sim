"""Causal one-shot re-observation after alpha.15 withdrawal source timeout."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import guarded_withdrawal as g

v,c,f,l=g.v,g.c,g.f,g.l
SIZES={"dev":((37,39),(48,50)),"holdout":((36,34),(42,43),(47,46),(51,53),(56,57))}
SEEDS={"dev":range(6271000,6271004),"holdout":range(6270100,6270112)}
MODES=("withdraw","reobserve")
MASSES=g.MASSES
RESERVE=75
MIN_STEPS=120

def remaining_steps(xyz,goal,original_height):
    delta=np.asarray(goal)-np.asarray(xyz)
    if delta[2]<.003: return None,"short_remainder"
    if np.linalg.norm(delta[:2])>.005: return None,"lateral_drift"
    n=max(MIN_STEPS,math.ceil(g.STEPS*np.linalg.norm(delta)/original_height))
    if n>g.STEPS:return None,"too_long"
    return n,None

def solve_remaining(arm,q,xyz,goal,yaw,original_height,budget):
    n,reason=remaining_steps(xyz,goal,original_height)
    if reason:return None,reason,None
    if budget<n+RESERVE:return None,"time_budget",dict(steps=n,budget=budget)
    qs=[q.copy()]
    try:
        for point in np.linspace(xyz,goal,13)[1:]:
            qs.append(arm.solve(point,yaw,qs[-1]))
    except ValueError as e:
        if not str(e).startswith("IK at"):raise
        return None,"ik",None
    qs=np.asarray(qs)
    t=np.linspace(0,1,n+1);s=12*t*t*(3-2*t)
    k=np.minimum(s.astype(int),11)
    path=qs[k]+(s-k)[:,None]*(qs[k+1]-qs[k])
    vel=np.diff(path,axis=0)/g.DT;ctrl=path[1:]+arm.lead*vel
    speed=float(np.max(np.abs(vel)))
    margin=min(float(np.min(path-arm.lo)),float(np.min(arm.hi-path)),
               float(np.min(ctrl-arm.lo)),float(np.min(arm.hi-ctrl)))
    if speed>1.5:return None,"speed",None
    if margin<.005:return None,"joint_margin",None
    return path,None,dict(steps=n,budget=budget,margin_rad=margin,max_speed=speed,
                          goal_tcp_m=np.asarray(goal).tolist(),remainder_m=float(goal[2]-xyz[2]))

def stop_reason(opening,latest,n,last_source):
    if opening<.054:return "opening_drop"
    if latest is not None and max(latest["force"])>.12:return "renewed_load"
    if last_source is not None and n-last_source>80:return "source_timeout"
    return None

class Trial(g.Trial):
    def measure_grip(self,obs,paths,mode):
        self.reobserve_enabled=mode=="reobserve"
        self.recovery=dict(mode=mode,status="not_applicable",stop=None,attempt=None,plan=None,
                           start=None,finish=None,second_stop=None,command=None,actual_start=None,
                           max_tcp_motion_m=0.,min_desk_m=None,min_object_m=None,contact_steps=0,
                           jaw_object_contact_steps=0,first_swept_collision=None,prefix=None,stop_prefix=None)
        self.recovery_path=None;self.recovery_cursor=0;self.recovery_hold=None
        self.recovery_last_source=None;self.recovery_hash=hashlib.sha256()
        r=super().measure_grip(obs,paths,"withdraw")
        if self.recovery["status"]=="waiting":self.recovery["status"]="no_eligible_window"
        r["recovery"]=self.recovery
        return r

    def choose(self,n,q,qd):
        q,qd=super().choose(n,q,qd)
        w=self.withdraw;z=self.recovery;stop=w["stop"]
        if stop is None or stop["reason"]!="source_timeout":return q,qd
        if z["stop"] is None:
            z["stop"]=stop["step"];z["stop_prefix"]=self.recovery_hash.hexdigest()
            z["status"]="waiting" if self.reobserve_enabled else "control"
        if not self.reobserve_enabled:return q,qd
        packets=g.recent(self.det_carry,self.trace,n-1,z["stop"])
        latest=packets[-1] if packets else None
        if z["status"]=="waiting":
            reason=stop_reason(self.arm.opening(),latest,n,None)
            if reason:
                z["status"]=reason;z["second_stop"]=dict(step=n,reason=reason,packet=latest)
                return q,qd
            settled=(len(self.joint_history)==21 and
                 np.linalg.norm(self.joint_history[-1]-self.joint_history[0])/.04<=.025 and
                 np.linalg.norm(self.d.qvel[:self.arm.n])<=.25)
            if self.planned["retreat"]-n<MIN_STEPS+RESERVE:
                z["status"]="time_budget_wait";z["attempt"]=n;z["prefix"]=self.recovery_hash.hexdigest()
                return q,qd
            if not settled or self.arm.opening()<.06 or not g.eligible(packets):return q,qd
            z["attempt"]=n;z["prefix"]=self.recovery_hash.hexdigest()
            original=np.asarray(w["plan"]["start_tcp_m"])
            height=w["plan"]["geometry"]["height_m"]
            goal=original+np.array([0.,0.,height])
            xyz=g.tcp(self.arm,self.d)
            cur=self.d.qpos[:self.arm.n].copy()
            path,reason,meta=solve_remaining(self.arm,cur,xyz,goal,self.withdraw_yaw,height,self.planned["retreat"]-n)
            z["plan"]=dict(start_tcp_m=xyz.tolist(),goal_tcp_m=goal.tolist(),start_q_rad=cur.tolist(),
                         packets=packets[-2:],geometry=meta,opening_m=float(self.arm.opening()),
                         speed_rad_s=float(np.linalg.norm(self.d.qvel[:self.arm.n])),
                         net_speed_rad_s=float(np.linalg.norm(self.joint_history[-1]-self.joint_history[0])/.04))
            if path is not None:
                reason,margin=g.preflight(self,path,float(self.arm.opening()))
                z["plan"]["min_static_m"]=margin
            if reason:
                z["status"]=reason;return q,qd
            z["plan"]["path_sha"]=hashlib.sha256(path.astype("<f8").tobytes()).hexdigest()
            z["plan"]["target_rad"]=path[-1].tolist()
            z["status"]="moving";z["start"]=n;self.recovery_path=path
            self.recovery_last_source=latest["source"]
        if z["status"]=="moving":
            if latest is not None:self.recovery_last_source=max(self.recovery_last_source,latest["source"])
            reason=stop_reason(self.arm.opening(),latest,n,self.recovery_last_source)
            if reason:
                z["status"]="interrupted";z["second_stop"]=dict(step=n,reason=reason,packet=latest)
                self.recovery_hold=self.d.qpos[:self.arm.n].copy()
            else:
                i=self.recovery_cursor+1
                target=self.recovery_path[i]
                velocity=(target-self.recovery_path[i-1])/g.DT
                if z["command"] is None:
                    z["command"]=dict(step=n,held=(q+self.arm.lead*qd).tolist(),actual=(target+self.arm.lead*velocity).tolist())
                self.recovery_cursor=i
                if i==len(self.recovery_path)-1:
                    z["status"]="completed";z["finish"]=n;self.recovery_hold=target.copy()
                return target,velocity
        if self.recovery_hold is not None:return self.recovery_hold,np.zeros_like(q)
        return q,qd

    def contact_sample(self,phase):
        forces,desk,bad=super().contact_sample(phase)
        z=self.recovery
        if z["attempt"] is None:
            self.recovery_hash.update(bytes.fromhex(f.p.pick.support.state_digest(self.d.qpos,self.d.qvel,self.d.ctrl)))
        if z["start"] is not None:
            d,m=self.d,self.m
            distance=float(np.linalg.norm(g.tcp(self.arm,d)-np.asarray(z["plan"]["start_tcp_m"])))
            z["max_tcp_motion_m"]=max(z["max_tcp_motion_m"],distance)
            if z["actual_start"] is None and distance>=.001:z["actual_start"]=self.steps
            pads=[i for i in self.finger_geoms if f.p.pick.pre.pair_mask(m,i,self.desk)]
            for key,geom in (("min_desk_m",self.desk),("min_object_m",self.object_geom)):
                val=min(float(mj.mj_geomDistance(m,d,i,geom,.1,None)) for i in pads)
                z[key]=val if z[key] is None else min(z[key],val)
            z["contact_steps"]+=int(bool(bad));z["jaw_object_contact_steps"]+=int(max(forces)>.01)
            if bad and z["first_swept_collision"] is None:
                z["first_swept_collision"]=dict(step=self.steps,phase=phase,contacts=bad)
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
    if reason!="complete" or plan["frame"]!=0:raise ValueError("unexpected clean observation")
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

def verify(row):
    if row["status"]!="admitted":assert not row["runs"];return
    assert len(row["runs"])==2 and row["path"] and row["model"]==f.s.DIGEST
    a,b=row["runs"]
    for mode,r in zip(MODES,(a,b)):
        z=r["recovery"];w=r["withdrawal"];i=r["intervention"]
        assert z["mode"]==mode and w["mode"]=="withdraw"
        alarm=i["alarm"].copy()
        if alarm["first"]:alarm["first"]={k:x for k,x in alarm["first"].items() if k!="prefix"}
        assert v.replay(r["telemetry"],row["args"],g.RULE,i["planned"])==alarm
        assert r["collision"]==bool(r["contacts_bad"])
        if z["stop"] is not None:
            assert w["stop"]["reason"]=="source_timeout" and z["stop"]==w["stop"]["step"]
        if z["start"] is not None:
            assert z["start"]==z["attempt"]==z["command"]["step"]>z["stop"]
            p=z["plan"];expected=np.asarray(w["plan"]["start_tcp_m"])+[0.,0.,w["plan"]["geometry"]["height_m"]]
            np.testing.assert_array_equal(p["goal_tcp_m"],expected)
            assert p["geometry"]["budget"]>=p["geometry"]["steps"]+RESERVE and p["min_static_m"]>=.002
            assert g.eligible(p["packets"]) and all(x["source"]>z["stop"] and x["arrival"]<z["start"] for x in p["packets"])
            assert len({x["source"] for x in p["packets"]})==2
            assert z["status"] in ("completed","interrupted")
    for k in ("first","prefixes","forces","boundary","steps","decisions","mass","inertia","stop","success"):
        assert a[k]==b[k],k
    for k in ("attempt","prefix","plan","start","first_command","stop","finish"):
        assert a["withdrawal"][k]==b["withdrawal"][k],k
    assert a["recovery"]["stop_prefix"]==b["recovery"]["stop_prefix"]
    assert a["intervention"]["alarm"]["first"]==b["intervention"]["alarm"]["first"]
    start=b["recovery"]["start"]
    if start is None:
        assert {k:x for k,x in a.items() if k!="recovery"}=={k:x for k,x in b.items() if k!="recovery"}
    else:
        assert [x for x in a["telemetry"]["trace"] if x[0]<start]==[x for x in b["telemetry"]["trace"] if x[0]<start]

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

def describe(rows):
    n=Counter();status=Counter();cases=[];delays=[];failure=[]
    for row in rows:
        if not row["runs"]:n["reject"]+=1;continue
        a,b=row["runs"];z=b["recovery"]
        status[z["status"]]+=1
        for mode,r in zip(MODES,(a,b)):
            abort=r["intervention"]["abort"] is not None
            for k,val in (("strict",r["success"]),("collision",r["collision"]),("high",r["peak"]>2),
                          ("release_failure",not r["released"]),("abort",abort),("safe",v.safe(r))):
                n[mode+"_"+k]+=int(val)
        delta=dict(safe_gain=v.safe(b) and not v.safe(a),safe_loss=v.safe(a) and not v.safe(b),
          new_collision=b["collision"] and not a["collision"],new_high=b["peak"]>2>=a["peak"],
          new_release_failure=a["released"] and not b["released"],lost_strict=a["success"] and not b["success"])
        for k,val in delta.items():n[k]+=int(val)
        if z["stop"] is not None:
            n["timeout"]+=1;n["timeout_safe_base"]+=int(v.safe(a));n["timeout_safe_reobserve"]+=int(v.safe(b))
            pure=not a["collision"] and a["released"] and a["gap"]<.05 and len(a["rest"])==50 and all(load>.1 and speed<=.01 for load,speed in a["rest"])
            n["pure_clearance_timeout"]+=int(pure);n["pure_clearance_rescued"]+=int(pure and v.safe(b))
            cases.append(dict(args=row["args"],delta=delta,base_gap_mm=a["gap"]*1000,
                reobserve_gap_mm=b["gap"]*1000,base_safe=v.safe(a),reobserve_safe=v.safe(b),pure_clearance=pure,
                initial=a["withdrawal"],recovery=z))
        if z["start"] is not None:
            n["motion"]+=1;n["motion_complete"]+=int(z["status"]=="completed")
            n["motion_collision"]+=int(z["first_swept_collision"] is not None)
            n["motion_jaw_object_contact"]+=int(z["jaw_object_contact_steps"]>0)
            if z["actual_start"] is not None:delays.append(2*(z["actual_start"]-z["start"]))
            if z["second_stop"]:failure.append(z["second_stop"]["reason"])
    return dict(n=len(rows),counts=dict(n),status=dict(status),cases=cases,
                second_stop=dict(Counter(failure)),motion_latency_ms=dict(n=len(delays),min=min(delays,default=None),
                median=float(np.median(delays)) if delays else None,max=max(delays,default=None)))
def summarize(rows):
    return dict(all=describe(rows),by_shape_mass={f"{s}_{m}":describe([r for r in rows if r["args"][1]==s and r["args"][-1]==m]) for s in c.ARMS for m in MASSES},actual=sum(len(r["runs"]) for r in rows))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SIZES,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--read",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not a.read:collect(a.split,a.out,a.workers)
    f.live.m.write(a.out/"summary.json",summarize(load(a.read or a.out,a.split)))
if __name__=="__main__":main()
