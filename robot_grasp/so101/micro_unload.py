"""Bounded micro-unload before ordinary abort withdrawal; simulation experiment."""
import argparse
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,lzma
from pathlib import Path
import numpy as np
import mujoco as mj
from robot_grasp.so101 import jaw_constraint_audit as a
from robot_grasp.so101 import jaw_contact_components as cp

g,v,c,f,l=a.g,a.v,a.c,a.f,a.l
SIZES={"dev":((41,43),(53,52)),"holdout":((40,38),(45,46),(49,50),(55,57),(58,56))}
SEEDS={"dev":range(6311000,6311004),"holdout":range(6310100,6310112)}
MASSES=g.MASSES
MODES=("base","up1","up2")
HISTORICAL=(("holdout","box",39,37,6300102,145),("holdout","box",39,37,6300103,135),
            ("holdout","box",43,46,6300102,145),("holdout","box",54,56,6300100,145),
            ("holdout","box",54,56,6300104,145),("holdout","box",57,58,6300108,145),
            ("holdout","cylinder",48,49,6300100,145),("holdout","cylinder",57,58,6300110,145))
STEPS=100
DT=.002

def packet_gate(p):
    return len(p)>=2 and p[-2]["source"]<p[-1]["source"] and all(max(x["force"])>=.15 for x in p[-2:])

def opening_gate(history):
    return (len(history)==51 and history[-1][0]-history[0][0]==50 and
            all(w<.06 and both>=1.999 for _,w,both in history) and
            abs(history[-1][1]-history[0][1])<.0005)

def scratch_xyz(arm,q):
    d=arm.ik;d.qpos[:arm.n]=q
    mj.mj_kinematics(arm.m,d);mj.mj_comPos(arm.m,d)
    return g.tcp(arm,d)

def path_for(e,amp):
    arm=e.arm;q=e.d.qpos[:arm.n].copy();xyz=scratch_xyz(arm,q).copy()
    try: end=arm.solve(xyz+[0.,0.,amp],e.withdraw_yaw,q)
    except ValueError as exc:
        if not str(exc).startswith("IK at"):raise
        return None,"ik",dict(start_tcp_m=xyz.tolist())
    t=np.linspace(0,1,STEPS+1);s=t**3*(10-15*t+6*t*t)
    p=q+s[:,None]*(end-q)
    vel=np.diff(p,axis=0)/DT
    accel=np.diff(np.vstack((np.zeros((1,arm.n)),vel,np.zeros((1,arm.n)))),axis=0)/DT
    ctrl=np.vstack((p[0],p[1:]+arm.lead*vel))
    margin=min(float(np.min(p-arm.lo)),float(np.min(arm.hi-p)),float(np.min(ctrl-arm.lo)),float(np.min(arm.hi-ctrl)))
    meta=dict(start_tcp_m=xyz.tolist(),target_tcp_m=(xyz+[0.,0.,amp]).tolist(),max_speed=float(np.max(abs(vel))),
              max_accel=float(np.max(abs(accel))),margin=margin)
    if margin<.005:return None,"joint_margin",meta
    if meta["max_speed"]>.5 or meta["max_accel"]>10:return None,"motion_limits",meta
    dis=np.array([scratch_xyz(arm,q)-xyz for q in np.vstack((p[::10],ctrl[::10],p[-1],ctrl[-1]))])
    meta.update(max_xy_m=float(np.max(np.linalg.norm(dis[:,:2],axis=1))),min_z_m=float(dis[:,2].min()),max_z_m=float(dis[:,2].max()))
    if meta["max_xy_m"]>.0005 or meta["min_z_m"]<-.00025 or meta["max_z_m"]>amp+.001:
        return None,"fk_bounds",meta
    reason,mn=g.preflight(e,p,e.arm.opening());meta["stock_static_m"]=mn
    if reason:return None,"stock_"+reason,meta
    reason,mn=asymmetric_preflight(e,p);meta["actual_static_m"]=mn
    if reason:return None,"actual_"+reason,meta
    meta["path_sha"]=hashlib.sha256(p.astype("<f8").tobytes()).hexdigest()
    return p,None,meta

def asymmetric_preflight(e,path):
    m,arm=e.m,e.arm;d=mj.MjData(m)
    jaws=e.d.qpos[arm.jaws].copy()
    d.joint("cube_free").qpos[:]=[4.,4.,4.,1.,0.,0.,0.]
    obj=e.object_geom;root=m.body_rootid[m.geom_bodyid[obj]]
    moving=[k for k in range(m.ngeom) if m.body_weldid[m.geom_bodyid[k]]!=0 and m.body_rootid[m.geom_bodyid[k]]!=root]
    pairs=[k for k in moving if f.p.pick.pre.pair_mask(m,k,e.desk)]
    vel=np.diff(path,axis=0)/DT;ctrl=np.vstack((path[0],path[1:]+arm.lead*vel));minimum=.1
    for i in sorted(set(range(0,len(path),10))|{len(path)-1}):
        for q in (path[i],ctrl[i]):
            d.qpos[:arm.n]=q;d.qpos[arm.jaws]=jaws
            mj.mj_fwdPosition(m,d)
            for ct in d.contact:
                x,y=map(int,ct.geom)
                if obj not in (x,y) and (x in moving or y in moving) and ct.dist<0:
                    return "robot_static_collision",float(ct.dist)
            dst=min(float(mj.mj_geomDistance(m,d,k,e.desk,.1,None)) for k in pairs)
            minimum=min(minimum,dst)
            if dst<.002:return "desk_margin",minimum
    return None,minimum

def force_eval(x):
    z=cp.decomposition(x)["groups"]["jaw_object"]
    jaw_z=0.;desk_z=0.
    for p in x["contacts"]:
        if "cube" not in p["bodies"]:continue
        sign=1 if p["bodies"][1]=="cube" else -1
        val=sign*sum(p["frame"][k][2]*p["wrench_local"][k] for k in range(3))
        if p["group"]=="jaw_object":jaw_z+=val
        elif p["group"]=="object_desk":desk_z+=val
    return dict(step=x["step"],solve_time=x["solve_time"],state_after_time=x["state_after_time"],
                downward_N=max(0.,-jaw_z),jaw_z_N=jaw_z,desk_z_N=desk_z,
                tangent_resist_N=sum(max(0.,-y) for y in z["tangent_N"]),
                opening_before_m=sum(x["pos_before_m"]),opening_after_m=sum(x["pos_after_m"]),ctrl=x["ctrl"])

class Trial(a.Trial):
    def measure_grip(self,obs,paths,mode):
        self.micro_mode=mode;self.open_history=deque(maxlen=51)
        self.micro=dict(mode=mode,status="waiting",trigger=None,plan=None,start=None,finish=None,
                        stop=None,actual_start=None,max_rise_m=0.,first_command=None)
        self.micro_path=None;self.micro_i=0;self.micro_source=None;self.support_series=[]
        r=super().measure_grip(obs,paths,"observe")
        z=r.pop("constraint_audit")
        info=[force_eval(x) for x in z["samples"] if r["intervention"]["abort"] is not None and x["step"]>r["intervention"]["abort"]["step"]]
        r["micro"]=dict(self.micro,force_series=info,support_series=self.support_series)
        return r

    def choose(self,n,q,qd):
        u=self.micro;w=self.withdraw
        if u["status"]=="moving":
            packets=g.recent(self.det_carry,self.trace,n-1,self.abort["step"])
            latest=packets[-1] if packets else None
            if latest:self.micro_source=max(self.micro_source,latest["source"])
            reason=None
            if n-self.micro_source>80:reason="source_timeout"
            elif latest and max(latest["force"])>u["trigger"]["peak"]+.5:reason="force_rise"
            elif self.arm.opening()<u["trigger"]["opening_m"]-.001:reason="opening_drop"
            elif latest and max(latest["force"])<=.055 and self.arm.opening()>=.06:reason="open_and_quiet"
            if reason:
                self.hold=self.d.qpos[:self.arm.n].copy();u["status"]="stopped"
                u["stop"]=dict(step=n,reason=reason,packet=latest);return self.hold,np.zeros_like(q)
            i=self.micro_i+1;target=self.micro_path[i];velocity=(target-self.micro_path[i-1])/DT
            if u["first_command"] is None:
                u["first_command"]=dict(step=n,stock=(q+self.arm.lead*qd).tolist(),actual=(target+self.arm.lead*velocity).tolist())
            self.micro_i=i
            if i==STEPS:
                u["status"]="completed";u["finish"]=n;self.hold=target.copy()
            return target,velocity
        q0,qd0=super().choose(n,q,qd)
        if w["attempt"] is not None or u["trigger"] is not None:return q0,qd0
        self.open_history.append((n,self.arm.opening(),float(min(self.d.ctrl[self.arm.n:]))))
        settled=(len(self.joint_history)==21 and np.linalg.norm(self.joint_history[-1]-self.joint_history[0])/.04<=.025
                 and np.linalg.norm(self.d.qvel[:self.arm.n])<=.25)
        if n-self.abort["step"]<100 or not settled or not opening_gate(self.open_history) or self.planned["retreat"]-n<500:
            return q0,qd0
        p=g.recent(self.det_carry,self.trace,n-1,self.abort["step"])
        if not packet_gate(p):return q0,qd0
        u["trigger"]=dict(step=n,opening_m=self.arm.opening(),packets=p[-2:],peak=max(max(x["force"]) for x in p[-2:]),
                           prefix=self.withdraw_prefix.hexdigest(),history=list(self.open_history),
                           joints=self.d.qpos[:self.arm.n].tolist(),jaw_positions=self.d.qpos[self.arm.jaws].tolist(),
                           budget=self.planned["retreat"]-n)
        if self.micro_mode=="base":u["status"]="shadow";return q0,qd0
        amp=float(self.micro_mode[-1])*.001
        path,reason,meta=path_for(self,amp);u["plan"]=meta
        if reason:u["status"]=reason;return q0,qd0
        u["status"]="moving";u["start"]=n;self.micro_path=path;self.micro_source=p[-1]["source"]
        return self.choose(n,q,qd)

    def contact_sample(self,phase):
        force,desk,bad=super().contact_sample(phase)
        if self.abort is not None:
            pos=self.d.joint("cube_free").qpos.copy()
            self.support_series.append([self.steps,float(desk),float(pos[2]),pos[3:].tolist(),bool(bad)])
        u=self.micro
        if u["start"] is not None:
            rise=float(g.tcp(self.arm,self.d)[2]-u["plan"]["start_tcp_m"][2])
            # Only evaluate during micro segment and 20ms after its completion, not later standard withdrawal.
            end=u["finish"] or (u["stop"] or {}).get("step")
            if end is None or self.steps<=end+10:
                u["max_rise_m"]=max(u["max_rise_m"],rise)
                if u["actual_start"] is None and rise>=.00005:u["actual_start"]=self.steps
        return force,desk,bad

def simulate(args,modes=MODES):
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
        return dict(args=list(args),status="clean_observation_reject",path=None,
                    depth=f.a.sha(frames[old["frame"]]),model=f.s.DIGEST,rule=g.RULE,runs=[],
                    observation_reject=dict(reason=reason,frame=old["frame"]))
    obs.update(candidate=plan["candidate"],observation=f.vision.propose(plan["image"]),depth_sha256=f.a.sha(plan["image"]))
    trial=Trial("so101",item)
    trial.models=f.s.frozen();trial.args=tuple(args[1:]);trial.scene_args=args;trial.rule=g.RULE;trial.loss_channel="mixed"
    arm=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=modes)
    runs=arm["values"].get(key,[])
    for r in runs:
        n=(r["first"] or {}).get("step")
        checkpoints=sorted({l.N}|({n} if n else set()))
        r["prefixes"]={str(k):r["prefixes"][k-1] for k in checkpoints}
    return dict(args=list(args),status=arm["status"],path=arm.get("path_hash"),depth=obs["depth_sha256"],
                model=f.s.DIGEST,rule=g.RULE,runs=runs)


def verify(row,modes):
    if row["status"]!="admitted":assert not row["runs"];return
    assert len(row["runs"])==len(modes)
    base=row["runs"][0]
    for mode,r in zip(modes,row["runs"]):
        u=r["micro"];assert u["mode"]==mode
        assert c.canonical(base["micro"]["trigger"])==c.canonical(u["trigger"])
        assert r["intervention"]["abort"]==base["intervention"]["abort"]
        if u["trigger"]:
            p=u["trigger"];assert opening_gate(p["history"]) and packet_gate(p["packets"])
            assert all(x["arrival"]<p["step"] and x["source"]>r["intervention"]["abort"]["step"] for x in p["packets"])
            assert p["budget"]>=500
        if u["start"] is None:
            assert c.canonical({k:x for k,x in r.items() if k!="micro"})==c.canonical({k:x for k,x in base.items() if k!="micro"})
        else:
            assert u["start"]==u["trigger"]["step"]==u["first_command"]["step"]
            assert u["plan"]["stock_static_m"]>=.002 and u["plan"]["actual_static_m"]>=.002
            assert u["status"] in ("completed","stopped")
            if u["actual_start"] is not None:assert u["actual_start"]>=u["start"]
            assert r["withdrawal"]["start"] is None or r["withdrawal"]["start"]>(u["finish"] or u["stop"]["step"])
        w=r["withdrawal"]
        if w["start"] is not None:
            assert g.eligible(w["plan"]["packets"]) and w["plan"]["opening_m"]>=.06
            assert w["plan"]["min_static_m"]>=.002 and all(x["arrival"]<w["start"] for x in w["plan"]["packets"])
        assert r["collision"]==bool(r["contacts_bad"])

def windows(base,cand):
    u=cand["micro"];s=u["actual_start"]
    if s is None:return None
    out={}
    force=[{x["step"]:x for x in r["micro"]["force_series"] if (x["step"]-1)%10==0} for r in (base,cand)]
    for name,lo,hi in (("before",s-50,s),("after",s+25,s+75)):
        keys=sorted(set(force[0])&set(force[1])&set(range(lo,hi)))
        if len(keys)<4:return dict(complete=False,reason="missing_matched_samples")
        out[name]=dict(steps=keys,lanes=[{k:float(np.median([q[n][k] for n in keys])) for k in ("downward_N","tangent_resist_N","desk_z_N")} for q in force])
    end=(u["finish"] or u["stop"]["step"])+10
    # Exact physical support records across entire motion and matched window.
    ss=[x for x in u["support_series"] if s-50<=x[0]<max(s+75,end+1)]
    if not ss or ss[0][0]!=s-50 or ss[-1][0]!=max(s+74,end):return dict(complete=False,reason="missing_support")
    assert all(y[0]==x[0]+1 for x,y in zip(ss,ss[1:]))
    first=ss[0];tilt=max(float(2*np.degrees(np.arccos(np.clip(abs(np.dot(first[3],x[3])),0,1)))) for x in ss)
    rise=max(float(x[2]-first[2]) for x in ss)
    support=all(x[1]>.1 for x in ss)
    out.update(complete=True,support=support,max_object_rise_m=rise,max_rotation_deg=tilt,
               min_desk_N=min(x[1] for x in ss),support_lost_steps=sum(x[1]<=.1 for x in ss))
    lower=True
    for k in ("downward_N","tangent_resist_N"):
        b0,c0=[q[k] for q in out["before"]["lanes"]];b1,c1=[q[k] for q in out["after"]["lanes"]]
        lower &= c1<b1 and c1-c0<b1-b0
    out["relief"]=bool(lower and support and rise<=.001 and tilt<=5.)
    return out

def describe(rows,modes):
    counts={m:Counter() for m in modes};statuses={m:Counter() for m in modes};cases=[]
    for row in rows:
        if not row["runs"]:
            for m in modes:counts[m]["reject"]+=1
            continue
        base=row["runs"][0]
        for m,r in zip(modes,row["runs"]):
            u=r["micro"];n=counts[m];statuses[m][u["status"]]+=1
            for k,x in dict(strict=r["success"],collision=r["collision"],high=r["peak"]>2,release_failure=not r["released"],
                abort=r["intervention"]["abort"] is not None,safe=v.safe(r),trigger=u["trigger"] is not None,
                motion=u["start"] is not None,actual_motion=u["actual_start"] is not None,
                strict_loss=base["success"] and not r["success"],new_collision=r["collision"] and not base["collision"],
                new_high=r["peak"]>2>=base["peak"],new_release_failure=not r["released"] and base["released"],
                safe_loss=v.safe(base) and not v.safe(r),safe_gain=v.safe(r) and not v.safe(base),
                release_gain=r["released"] and not base["released"]).items():n[k]+=int(x)
            if u["trigger"] is not None and m!="base":
                win=windows(base,r)
                n["supported_relief"]+=int(bool(win and win.get("relief")))
                n["unsupported_or_moved"]+=int(bool(u["start"] is not None and (not win or not win.get("complete") or not win["support"] or win["max_object_rise_m"]>.001 or win["max_rotation_deg"]>5.)))
                cases.append(dict(args=row["args"],mode=m,status=u["status"],trigger=u["trigger"],plan=u["plan"],
                    start=u["start"],finish=u["finish"],stop=u["stop"],actual_start=u["actual_start"],max_rise_m=u["max_rise_m"],
                    window=win,base_safe=v.safe(base),safe=v.safe(r),base_released=base["released"],released=r["released"],
                    base_gap_mm=1000*base["gap"],gap_mm=1000*r["gap"],collision=r["collision"],base_collision=base["collision"],
                    high=r["peak"]>2,base_high=base["peak"]>2))
    return dict(n=len(rows),counts={m:dict(x) for m,x in counts.items()},statuses={m:dict(x) for m,x in statuses.items()},
                actual=sum(len(x["runs"]) for x in rows)),cases

def selection(summary):
    acceptable=[]
    for m in MODES[1:]:
        n=summary["counts"][m]
        if not any(n.get(k,0) for k in ("strict_loss","new_collision","new_high","new_release_failure","safe_loss","unsupported_or_moved")) and n.get("supported_relief",0)>0 and (n.get("safe_gain",0)>0 or n.get("release_gain",0)>0):
            acceptable.append(m)
    return max(acceptable,key=lambda m:(summary["counts"][m]["safe_gain"],summary["counts"][m]["release_gain"],-int(m[-1]))) if acceptable else None

def jobs(split):
    return [(split,shape,w,h,seed,mass) for shape in c.ARMS for w,h in SIZES[split] for seed in SEEDS[split] for mass in MASSES]
def shard(task):
    split,shape,i,j,out,modes=task;w,h=SIZES[split][i]
    rows=[simulate((split,shape,w,h,seed,mass),modes) for seed in SEEDS[split][j:j+2] for mass in MASSES]
    for r in rows:verify(r,modes)
    p=out/shape/f"{i}-{j:02}.json.xz";tmp=p.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(c.canonical(rows),preset=4));tmp.replace(p)
    print(split,shape,i,j,"complete",flush=True)
def load(out,split,modes):
    rows=[r for shape in c.ARMS for p in sorted((out/shape).glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    keys=[tuple(r["args"]) for r in rows];assert len(keys)==len(set(keys))==len(jobs(split)) and set(keys)==set(jobs(split))
    for r in rows:verify(r,modes)
    return rows
def collect(split,out,workers,modes):
    tasks=[]
    for shape in c.ARMS:
        (out/shape).mkdir(parents=True,exist_ok=True)
        for i in range(len(SIZES[split])):
            for j in range(0,len(SEEDS[split]),2):
                p=out/shape/f"{i}-{j:02}.json.xz"
                if p.exists():
                    rows=json.loads(lzma.decompress(p.read_bytes()));assert len(rows)==12
                    for r in rows:verify(r,modes)
                else:tasks.append((split,shape,i,j,out,modes))
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:list(pool.map(shard,tasks))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=(*SIZES,"historical"),required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--read",type=Path);p.add_argument("--frozen",type=Path)
    opt=p.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    modes=MODES
    if opt.split!="dev":
        if opt.frozen is None:p.error("requires frozen dev selection")
        frozen=json.loads(opt.frozen.read_bytes())
        if opt.split=="holdout":
            if frozen["selected"] not in MODES[1:]:p.error("no development-admitted candidate")
            modes=("base",frozen["selected"])
    if opt.split=="historical":
        if opt.read:rows=json.loads(lzma.decompress((opt.read/"replay.json.xz").read_bytes()))
        else:
            rows=[simulate(args,modes) for args in HISTORICAL]
            (opt.out/"replay.json.xz").write_bytes(lzma.compress(c.canonical(rows),preset=4))
        assert [tuple(r["args"]) for r in rows]==list(HISTORICAL)
        for r in rows:verify(r,modes)
    else:
        if not opt.read:collect(opt.split,opt.out,opt.workers,modes)
        rows=load(opt.read or opt.out,opt.split,modes)
    s,cases=describe(rows,modes)
    f.live.m.write(opt.out/"summary.json",s);f.live.m.write(opt.out/"cases.json",cases)
    if opt.split=="dev":f.live.m.write(opt.out/"selection.json",dict(selected=selection(s)))
if __name__=="__main__":main()
