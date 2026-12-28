"""Paired one-shot withdrawal after frozen alpha.14 stop/open, simulation only."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import carry_intervention as v

c,f,l=v.c,v.f,v.l
SIZES={"dev":((36,38),(48,47)),"holdout":((34,32),(40,41),(45,44),(49,51),(54,55))}
SEEDS={"dev":range(6251000,6251004),"holdout":range(6250100,6250112)}
MASSES=v.MASSES
MODES=("both","withdraw")
RULE="phase"
DT=.002
STEPS=325
STRIDE=10


def recent(det,trace,step,alarm_step):
    """Causal post-alarm source window. Use only delivered force and aperture."""
    packets=[]
    for j in range(max(0,len(trace)-12),len(trace)):
        source=trace[j]
        delivery=source[0]+20
        if delivery>step or step-delivery>40 or source[0]<=alarm_step or not det.keep[j]:
            continue
        if source[1] not in ("carry","place","release","retreat"):
            continue
        force=np.maximum(0.,np.asarray(source[2:4])+det.noise[j])
        packets.append(dict(source=source[0],arrival=delivery,force=force.tolist(),gap_mm=float(source[5]+det.gap[j])))
    return packets


def eligible(packets):
    return len(packets)>=2 and all(max(x["force"])<=.055 and x["gap_mm"]>=58 for x in packets[-2:])


def tcp(arm,d):
    return d.xpos[arm.hand]+d.xmat[arm.hand].reshape(3,3)@arm.tcp


def solve_path(arm,q,xyz,yaw):
    distance=min(.06,.19-xyz[2])
    if distance<.02:
        return None,"short_vertical",None
    points=np.linspace(0,distance,13)
    qs=[q.copy()]
    try:
        for z in points[1:]:
            qs.append(arm.solve(xyz+np.array([0.,0.,z]),yaw,qs[-1]))
    except ValueError as e:
        if not str(e).startswith("IK at"): raise
        return None,"ik",None
    # Smooth progress across piecewise-linear IK waypoints.
    q=np.asarray(qs)
    t=np.linspace(0,1,STEPS+1)
    s=12*t*t*(3-2*t)
    k=np.minimum(s.astype(int),11)
    path=q[k]+(s-k)[:,None]*(q[k+1]-q[k])
    vel=np.diff(path,axis=0)/DT
    if np.max(np.abs(vel))>1.5:
        return None,"speed",None
    ctrl=path[1:]+arm.lead*vel
    margin=min(float(np.min(path-arm.lo)),float(np.min(arm.hi-path)),
               float(np.min(ctrl-arm.lo)),float(np.min(arm.hi-ctrl)))
    if margin<.005: return None,"joint_margin",None
    return path,None,dict(height_m=float(distance),margin_rad=margin,max_speed=float(np.max(np.abs(vel))))


def preflight(e,path,width):
    """Robot and calibrated static scene only. The unknown object is absent from this query."""
    m=e.m; arm=e.arm
    d=mj.MjData(m)
    d.qpos[:arm.n]=path[0]
    # No copying object state. This inert dummy is outside the robot workspace.
    d.joint("cube_free").qpos[:]=[4.,4.,4.,1.,0.,0.,0.]
    desk=e.desk
    obj=e.object_geom
    root=m.body_rootid[m.geom_bodyid[obj]]
    moving=[g for g in range(m.ngeom) if m.body_weldid[m.geom_bodyid[g]]!=0 and m.body_rootid[m.geom_bodyid[g]]!=root]
    mask=f.p.pick.pre.pair_mask
    pairs=[g for g in moving if mask(m,g,desk)]
    vel=np.diff(path,axis=0)/DT
    ctrl=np.vstack((path[0],path[1:]+arm.lead*vel))
    minimum=.1
    for w in (width,.064):
        for i in sorted(set(range(0,len(path),STRIDE))|{len(path)-1}):
            for q in (path[i],ctrl[i]):
                d.qpos[:arm.n]=q
                d.qpos[arm.jaws]=np.asarray(arm.arm.signs)*w/2
                # Scratch forward position computes contacts with the dummy object far away.
                mj.mj_fwdPosition(m,d)
                for contact in d.contact:
                    a,b=map(int,contact.geom)
                    if obj not in (a,b) and (a in moving or b in moving) and contact.dist<0:
                        return "robot_static_collision",float(contact.dist)
                dist=min(float(mj.mj_geomDistance(m,d,g,desk,.1,None)) for g in pairs)
                minimum=min(minimum,dist)
                if dist<.002: return "desk_margin",minimum
    return None,minimum


class Trial(v.Trial):
    def measure_grip(self,obs,paths,mode):
        self.withdraw_enabled=mode=="withdraw"
        self.withdraw=dict(status="no_alarm",attempt=None,start=None,finish=None,stop=None,plan=None,
                           prefix=None,first_command=None,actual_start=None,max_tcp_motion_m=0.,
                           min_desk_m=None,min_object_m=None,contact_steps=0,
                           jaw_object_contact_steps=0,first_swept_collision=None)
        self.withdraw_path=None
        self.withdraw_hold=None
        self.withdraw_cursor=0
        self.withdraw_prefix=hashlib.sha256()
        self.withdraw_yaw=obs["candidate"]["yaw_deg"]
        self.last_source=None
        self.last_preflight=None
        self.joint_history=deque(maxlen=21)
        r=super().measure_grip(obs,paths,"both")
        r["withdrawal"]=dict(mode=mode,**self.withdraw)
        if self.abort is not None and mode=="both":
            r["withdrawal"]["shadow_status"]=r["withdrawal"]["status"]
            r["withdrawal"]["status"]="control"
        elif self.abort is not None and self.withdraw["status"]=="waiting":
            r["withdrawal"]["status"]="no_eligible_window"
        return r

    def maybe_plan(self,n):
        w=self.withdraw
        if self.abort is None or w["attempt"] is not None:
            return
        w["status"]="waiting"
        settled=(len(self.joint_history)==21 and
                 np.linalg.norm(self.joint_history[-1]-self.joint_history[0])/.04<=.025 and
                 np.linalg.norm(self.d.qvel[:self.arm.n])<=.25)
        if n-self.abort["step"]<100 or not settled or self.arm.opening()<.06:
            return
        if self.planned["retreat"]-n<400:
            w["status"]="time_budget"
            w["attempt"]=n
            w["prefix"]=self.withdraw_prefix.hexdigest()
            return
        packets=recent(self.det_carry,self.trace,n-1,self.abort["step"])
        if not eligible(packets): return
        w["attempt"]=n
        w["prefix"]=self.withdraw_prefix.hexdigest()
        xyz=tcp(self.arm,self.d)
        q=self.d.qpos[:self.arm.n].copy()
        path,reason,meta=solve_path(self.arm,q,xyz,self.withdraw_yaw)
        w["plan"]=dict(start_tcp_m=xyz.tolist(),start_q_rad=q.tolist(),packets=packets[-2:],
                       opening_m=float(self.arm.opening()),speed_rad_s=float(np.linalg.norm(self.d.qvel[:self.arm.n])),
                       net_speed_rad_s=float(np.linalg.norm(self.joint_history[-1]-self.joint_history[0])/.04),geometry=meta)
        if path is not None:
            reason,margin=preflight(self,path,float(self.arm.opening()))
            w["plan"]["min_static_m"]=margin
        if reason:
            w["status"]=reason
            return
        w["plan"]["path_sha"]=hashlib.sha256(path.astype("<f8").tobytes()).hexdigest()
        w["plan"]["target_rad"]=path[-1].tolist()
        if not self.withdraw_enabled:
            w["status"]="shadow_admitted"
            return
        w["status"]="moving"
        w["start"]=n
        self.withdraw_path=path
        self.last_source=packets[-1]["source"]

    def choose(self,n,q,qd):
        w=self.withdraw
        self.maybe_plan(n)
        if w["status"]=="moving":
            packets=recent(self.det_carry,self.trace,n-1,self.abort["step"])
            latest=packets[-1] if packets else None
            if latest is not None: self.last_source=max(self.last_source,latest["source"])
            reason=None
            if self.arm.opening()<.054: reason="opening_drop"
            elif latest is not None and max(latest["force"])>.12: reason="renewed_load"
            elif n-self.last_source>80: reason="source_timeout"
            if reason:
                w["stop"]=dict(step=n,reason=reason,packet=latest)
                w["status"]="interrupted"
                self.withdraw_hold=self.d.qpos[:self.arm.n].copy()
            else:
                i=self.withdraw_cursor+1
                target=self.withdraw_path[i]
                velocity=(target-self.withdraw_path[i-1])/DT
                if w["first_command"] is None:
                    w["first_command"]=dict(step=n,stock=(q+self.arm.lead*qd).tolist(),actual=(target+self.arm.lead*velocity).tolist())
                self.withdraw_cursor=i
                if i==STEPS:
                    w["finish"]=n
                    w["status"]="completed"
                    self.withdraw_hold=target.copy()
                return target,velocity
        if self.withdraw_hold is not None:
            return self.withdraw_hold,np.zeros_like(q)
        return q,qd

    def execute(self,paths):
        original=self.arm.step
        def capture(q,qd,effort):
            n=self.steps+1
            if self.abort is not None:
                if self.withdraw_enabled: q,qd=self.choose(n,q,qd)
                else: self.maybe_plan(n)
            original(q,qd,effort)
        # The parent wrapper still owns all abort and jaw commands; ours receives those.
        self.arm.step=capture
        try: return super().execute(paths)
        finally: self.arm.step=original

    def contact_sample(self,phase):
        forces,desk,bad=super().contact_sample(phase)
        w=self.withdraw
        self.joint_history.append(self.d.qpos[:self.arm.n].copy())
        if w["attempt"] is None:
            self.withdraw_prefix.update(bytes.fromhex(f.p.pick.support.state_digest(self.d.qpos,self.d.qvel,self.d.ctrl)))
        if w["start"] is not None:
            # Evaluator-only truth; never used for admission or controller decisions.
            d,m=self.d,self.m
            distance=float(np.linalg.norm(tcp(self.arm,d)-np.asarray(w["plan"]["start_tcp_m"])))
            w["max_tcp_motion_m"]=max(w["max_tcp_motion_m"],distance)
            if w["actual_start"] is None and distance>=.001: w["actual_start"]=self.steps
            pads=[g for g in self.finger_geoms if f.p.pick.pre.pair_mask(m,g,self.desk)]
            gdesk=min(float(mj.mj_geomDistance(m,d,g,self.desk,.1,None)) for g in pads)
            gobject=min(float(mj.mj_geomDistance(m,d,g,self.object_geom,.1,None)) for g in pads)
            for key,val in (("min_desk_m",gdesk),("min_object_m",gobject)):
                w[key]=val if w[key] is None else min(w[key],val)
            w["contact_steps"]+=int(bool(bad))
            w["jaw_object_contact_steps"]+=int(max(forces)>.01)
            if bad and w["first_swept_collision"] is None:
                w["first_swept_collision"]=dict(step=self.steps,phase=phase,contacts=bad)
        return forces,desk,bad


def simulate(args):
    split,shape,w,h,seed,mass=args
    physical=tuple(args[1:])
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
    trial.models=f.s.frozen();trial.args=physical;trial.scene_args=args;trial.rule=RULE;trial.loss_channel="mixed"
    arm=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=MODES)
    runs=arm["values"].get(key,[])
    for r in runs:
        n=(r["first"] or {}).get("step")
        checkpoints=sorted({l.N}|({n} if n else set()))
        r["prefixes"]={str(k):r["prefixes"][k-1] for k in checkpoints}
    return dict(args=list(args),status=arm["status"],path=arm.get("path_hash"),depth=obs["depth_sha256"],
                model=f.s.DIGEST,rule=RULE,runs=runs)


def verify(row):
    if row["status"]!="admitted":
        assert not row["runs"]
        return
    assert len(row["runs"])==2 and row["path"] and row["model"]==f.s.DIGEST
    a,b=row["runs"]
    for r,mode in zip((a,b),MODES):
        i=r["intervention"];w=r["withdrawal"]
        assert w["mode"]==mode and i["mode"]=="both" and i["rule"]==RULE
        alarm=i["alarm"].copy()
        if alarm["first"]: alarm["first"]={k:x for k,x in alarm["first"].items() if k!="prefix"}
        assert v.replay(r["telemetry"],row["args"],RULE,i["planned"])==alarm
        assert r["collision"]==bool(r["contacts_bad"])
        if w["start"] is not None:
            assert w["first_command"]["step"]==w["start"] and w["start"]==w["attempt"] and w["start"]>i["abort"]["step"]
            assert w["plan"]["min_static_m"]>=.002
            assert eligible(w["plan"]["packets"])
            assert all(p["arrival"]<w["start"] for p in w["plan"]["packets"])
            assert w["status"] in ("completed","interrupted")
            assert w["actual_start"] is None or w["actual_start"]>=w["start"]
    for k in ("first","prefixes","forces","boundary","steps","decisions","mass","inertia","stop","success"):
        assert a[k]==b[k],k
    assert a["intervention"]["alarm"]["first"]==b["intervention"]["alarm"]["first"]
    assert a["intervention"]["abort"]==b["intervention"]["abort"]
    for k in ("attempt","prefix","plan"):
        assert a["withdrawal"][k]==b["withdrawal"][k],k
    start=b["withdrawal"]["start"]
    if start is None:
        assert {k:x for k,x in a.items() if k!="withdrawal"}=={k:x for k,x in b.items() if k!="withdrawal"}
    else:
        assert [x for x in a["telemetry"]["trace"] if x[0]<start]==[x for x in b["telemetry"]["trace"] if x[0]<start]


def jobs(split):
    return [(split,shape,w,h,seed,mass) for shape in c.ARMS for w,h in SIZES[split] for seed in SEEDS[split] for mass in MASSES]


def shard(task):
    split,shape,i,j,out=task
    w,h=SIZES[split][i]
    rows=[simulate((split,shape,w,h,seed,mass)) for seed in SEEDS[split][j:j+2] for mass in MASSES]
    for r in rows: verify(r)
    (out/shape/f"{i}-{j:02}.json.xz").write_bytes(lzma.compress(c.canonical(rows),preset=4))
    print(split,shape,i,j,"complete",flush=True)


def collect(split,out,workers):
    tasks=[]
    for shape in c.ARMS:
        (out/shape).mkdir(parents=True,exist_ok=True)
        tasks.extend((split,shape,i,j,out) for i in range(len(SIZES[split])) for j in range(0,len(SEEDS[split]),2))
    with ProcessPoolExecutor(workers) as pool: list(pool.map(shard,tasks))


def load(out,split):
    rows=[r for s in c.ARMS for p in sorted((out/s).glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    keys=[tuple(r["args"]) for r in rows]
    assert len(keys)==len(set(keys))==len(jobs(split)) and set(keys)==set(jobs(split))
    return rows


def describe(rows):
    counts=Counter();status=Counter();cases={k:[] for k in ("safe_gain","safe_loss","new_collision","new_high","new_release_failure")}
    sep=[[],[]];peaks=[0.,0.];sweep_desk=[];sweep_object=[];delay=[]
    for row in rows:
        if not row["runs"]: counts["reject"]+=1;continue
        a,b=row["runs"];w=b["withdrawal"]
        aborted=b["intervention"]["abort"] is not None
        status[w["status"]]+=1
        for i,r in enumerate((a,b)):
            mode=MODES[i]
            counts[mode+"_strict"]+=int(r["success"])
            counts[mode+"_collision"]+=int(r["collision"])
            counts[mode+"_high"]+=int(r["peak"]>2)
            counts[mode+"_release_failure"]+=int(not r["released"])
            counts[mode+"_safe"]+=int(v.safe(r))
            counts[mode+"_safe_low"]+=int(v.safe(r) and r["peak"]<=2)
            peaks[i]=max(peaks[i],r["peak"])
            if aborted: sep[i].append(r["gap"]*1000)
        counts["aborts"]+=int(aborted)
        counts["lost_strict"]+=int(a["success"] and not b["success"])
        tags=dict(safe_gain=v.safe(b) and not v.safe(a),safe_loss=v.safe(a) and not v.safe(b),
                  new_collision=b["collision"] and not a["collision"],new_high=b["peak"]>2>=a["peak"],
                  new_release_failure=a["released"] and not b["released"])
        for k,x in tags.items():
            counts[k]+=int(x)
            if x: cases[k].append("/".join(map(str,row["args"][1:])))
        if w["start"] is not None:
            counts["motion"]+=1
            counts["motion_collision"]+=int(w["first_swept_collision"] is not None)
            counts["motion_jaw_object_contact"]+=int(w["jaw_object_contact_steps"]>0)
            event=a["telemetry"]["events"].get("jaw_collision")
            counts["collision_before_withdrawal"]+=int(event is not None and event["step"]<w["start"])
            counts["motion_completed"]+=int(w["status"]=="completed")
            if w["actual_start"] is not None: delay.append(2*(w["actual_start"]-w["start"]))
            sweep_desk.append(1000*w["min_desk_m"]);sweep_object.append(1000*w["min_object_m"])
    stats=lambda x:dict(n=len(x),min=min(x,default=None),median=float(np.median(x)) if x else None,max=max(x,default=None))
    return dict(n=len(rows),counts=dict(counts),status=dict(status),cases=cases,peak_N=peaks,
                terminal_separation_mm=dict(zip(MODES,map(stats,sep))),sweep_desk_mm=stats(sweep_desk),sweep_object_mm=stats(sweep_object),
                motion_response_ms=stats(delay))


def summarize(rows):
    for r in rows: verify(r)
    return dict(all=describe(rows),by_mass={str(m):describe([r for r in rows if r["args"][-1]==m]) for m in MASSES},
                by_shape_mass={f"{s}_{m}":describe([r for r in rows if r["args"][1]==s and r["args"][-1]==m]) for s in c.ARMS for m in MASSES},
                actual=sum(len(r["runs"]) for r in rows),rule=RULE)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SIZES,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);p.add_argument("--read",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not a.read: collect(a.split,a.out,a.workers)
    f.live.m.write(a.out/"summary.json",summarize(load(a.read or a.out,a.split)))


if __name__=="__main__":
    main()
