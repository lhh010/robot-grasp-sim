"""One bounded successful prefix after original withdrawal IK nonconvergence."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import guarded_withdrawal as g
from robot_grasp.core.lab import rotation
v,c,f,l=g.v,g.c,g.f,g.l
SIZES={"dev":((38,40),(49,48)),"holdout":((37,35),(43,44),(48,46),(52,54),(57,58))}
SEEDS={"dev":range(6281000,6281004),"holdout":range(6280100,6280112)}
MODES=("withdraw","prefix")
MASSES=g.MASSES


def prefix_geometry(arm,q,xyz,yaw,diagnostic=True):
    distance=min(.06,.19-xyz[2])
    if distance<.02:return None,"short_vertical",None
    points=np.linspace(0,distance,13)
    qs=[q.copy()]
    info=dict(original_height_m=float(distance),original_goal_m=(xyz+[0.,0.,distance]).tolist(),
              failure_index=None,successful_waypoints=0,failed_xyz_m=None,error=None,residual_m=None,
              orientation_rad=None,failed_q_rad=None,failed_joint_margin_rad=None,
              previous_q_rad=None,previous_joint_margin_rad=None,prefix_height_m=None)
    for i,z in enumerate(points[1:],1):
        target=xyz+np.array([0.,0.,z])
        try:
            qs.append(arm.solve(target,yaw,qs[-1]))
        except ValueError as e:
            if not str(e).startswith("IK at"):raise
            prev=qs[-1]
            info.update(failure_index=i,successful_waypoints=i-1,failed_xyz_m=target.tolist(),
                error=str(e),previous_q_rad=prev.tolist(),
                previous_joint_margin_rad=float(min(np.min(prev-arm.lo),np.min(arm.hi-prev))),
                prefix_height_m=float(points[i-1]))
            if diagnostic:
                d=arm.ik
                cur=d.qpos[:arm.n].copy()
                pos=g.tcp(arm,d)
                target_q=np.empty(4)
                mj.mju_mat2Quat(target_q,(rotation(yaw)@arm.frame).ravel())
                rot=np.empty(3);mj.mju_subQuat(rot,target_q,d.xquat[arm.hand])
                info.update(residual_m=float(np.linalg.norm(target-pos)),orientation_rad=float(np.linalg.norm(rot)),
                    failed_q_rad=cur.tolist(),failed_joint_margin_rad=float(min(np.min(cur-arm.lo),np.min(arm.hi-cur))))
            break
    if info["failure_index"] is None:return None,"original_solved",info
    if info["prefix_height_m"]<.02:return None,"short_prefix",info
    qs=np.asarray(qs);kmax=len(qs)-1
    t=np.linspace(0,1,g.STEPS+1);s=kmax*t*t*(3-2*t)
    k=np.minimum(s.astype(int),kmax-1);path=qs[k]+(s-k)[:,None]*(qs[k+1]-qs[k])
    vel=np.diff(path,axis=0)/g.DT;ctrl=path[1:]+arm.lead*vel
    speed=float(np.max(np.abs(vel)))
    margin=min(float(np.min(path-arm.lo)),float(np.min(arm.hi-path)),
               float(np.min(ctrl-arm.lo)),float(np.min(arm.hi-ctrl)))
    info.update(height_m=info["prefix_height_m"],margin_rad=margin,max_speed=speed,
                prefix_goal_m=(xyz+[0,0,info["prefix_height_m"]]).tolist())
    if speed>1.5:return None,"speed",info
    if margin<.005:return None,"joint_margin",info
    return path,None,info


class Trial(g.Trial):
    def measure_grip(self,obs,paths,mode):
        self.prefix_enabled=mode=="prefix"
        self.fallback=dict(mode=mode,status="not_applicable",attempt=None,diagnostic=None,static_m=None,path_sha=None)
        r=super().measure_grip(obs,paths,"withdraw")
        r["fallback"]=self.fallback
        return r

    def maybe_plan(self,n):
        super().maybe_plan(n)
        w=self.withdraw;z=self.fallback
        if w["status"]!="ik" or z["attempt"] is not None:return
        p=w["plan"]
        z["attempt"]=n
        path,reason,info=prefix_geometry(self.arm,np.asarray(p["start_q_rad"]),np.asarray(p["start_tcp_m"]),self.withdraw_yaw)
        assert reason!="original_solved","original IK denial did not replay"
        assert info and info["failure_index"] is not None
        z["diagnostic"]=info
        if path is not None:
            reason,margin=g.preflight(self,path,float(self.arm.opening()))
            z["static_m"]=margin
        if reason:
            z["status"]=reason;return
        z["path_sha"]=hashlib.sha256(path.astype("<f8").tobytes()).hexdigest()
        z["status"]="admitted" if self.prefix_enabled else "shadow_admitted"
        if not self.prefix_enabled:return
        p["geometry"]=dict(height_m=info["height_m"],margin_rad=info["margin_rad"],max_speed=info["max_speed"])
        p["min_static_m"]=z["static_m"];p["path_sha"]=z["path_sha"];p["target_rad"]=path[-1].tolist()
        w["status"]="moving";w["start"]=n;self.withdraw_path=path
        self.last_source=p["packets"][-1]["source"]


def simulate(args):
    split,shape,w,h,seed,mass=args
    item=f.vision.Fixture("stop_0",shape,(w,w,h));key="90g_mu1.0"
    model,data=f.live.begin(item,key)
    body=model.geom_bodyid[model.geom("shape").id];model.body_inertia[body]*=mass/90
    model.body_mass[body]=mass/1000;mj.mj_setConst(model,data)
    with mj.Renderer(model,height=f.vision.PIXELS,width=f.vision.PIXELS) as rr:
        obs,exposures,_=f.live.observe(item,seed,0,"clean",model,data,rr)
    frames,_=f.a.frames_of(obs,exposures,"clean",0);_,old=f.a.observe_plan(frames)
    plan,reason=f.fresh(old,frames[old["frame"]])
    if reason!="complete" or plan["frame"]!=0:raise ValueError("unexpected clean observation")
    obs.update(candidate=plan["candidate"],observation=f.vision.propose(plan["image"]),depth_sha256=f.a.sha(plan["image"]))
    trial=Trial("so101",item);trial.models=f.s.frozen();trial.args=tuple(args[1:])
    trial.scene_args=args;trial.rule=g.RULE;trial.loss_channel="mixed"
    arm=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=MODES)
    runs=arm["values"].get(key,[])
    for r in runs:
        n=(r["first"] or {}).get("step");checkpoints=sorted({l.N}|({n} if n else set()))
        r["prefixes"]={str(k):r["prefixes"][k-1] for k in checkpoints}
    return dict(args=list(args),status=arm["status"],path=arm.get("path_hash"),depth=obs["depth_sha256"],model=f.s.DIGEST,rule=g.RULE,runs=runs)


def verify(row):
    if row["status"]!="admitted":assert not row["runs"];return
    assert len(row["runs"])==2 and row["path"] and row["model"]==f.s.DIGEST
    a,b=row["runs"];x,y=a["fallback"],b["fallback"]
    assert x["mode"]=="withdraw" and y["mode"]=="prefix"
    for r in (a,b):
        i=r["intervention"];alarm=i["alarm"].copy()
        if alarm["first"]:alarm["first"]={k:val for k,val in alarm["first"].items() if k!="prefix"}
        assert v.replay(r["telemetry"],row["args"],g.RULE,i["planned"])==alarm
        assert r["collision"]==bool(r["contacts_bad"])
    for k in ("first","prefixes","forces","boundary","steps","decisions","mass","inertia","stop","success"):
        assert a[k]==b[k],k
    for k in ("attempt","diagnostic","static_m","path_sha"):assert x[k]==y[k],k
    aw,bw=a["withdrawal"],b["withdrawal"]
    assert aw["attempt"]==bw["attempt"] and aw["prefix"]==bw["prefix"]
    assert a["intervention"]["alarm"]["first"]==b["intervention"]["alarm"]["first"]
    if y["status"]!="admitted":
        assert {k:val for k,val in a.items() if k!="fallback"}=={k:val for k,val in b.items() if k!="fallback"}
    else:
        p=y["diagnostic"]
        assert aw["status"]=="ik" and x["status"]=="shadow_admitted"
        assert 1<=p["failure_index"]<=12 and p["successful_waypoints"]==p["failure_index"]-1
        assert .02<=p["prefix_height_m"]<p["original_height_m"]
        assert y["static_m"]>=.002 and p["margin_rad"]>=.005 and p["max_speed"]<=1.5
        assert bw["start"]==y["attempt"]==bw["first_command"]["step"]
        assert bw["plan"]["path_sha"]==y["path_sha"] and g.eligible(bw["plan"]["packets"])
        assert all(t["arrival"]<bw["start"] for t in bw["plan"]["packets"])
        assert [t for t in a["telemetry"]["trace"] if t[0]<bw["start"]]==[t for t in b["telemetry"]["trace"] if t[0]<bw["start"]]


def jobs(split):
    return [(split,shape,w,h,seed,mass) for shape in c.ARMS for w,h in SIZES[split] for seed in SEEDS[split] for mass in MASSES]
def shard(task):
    split,shape,i,j,out=task;w,h=SIZES[split][i]
    rows=[simulate((split,shape,w,h,seed,mass)) for seed in SEEDS[split][j:j+2] for mass in MASSES]
    for row in rows:verify(row)
    p=out/shape/f"{i}-{j:02}.json.xz";tmp=p.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(c.canonical(rows),preset=4));tmp.replace(p)
    print(split,shape,i,j,"complete",flush=True)
def load(out,split):
    rows=[r for shape in c.ARMS for p in sorted((out/shape).glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    keys=[tuple(r["args"]) for r in rows];assert len(keys)==len(set(keys))==len(jobs(split)) and set(keys)==set(jobs(split))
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
    n=Counter();status=Counter();fail_step=Counter();cases=[];separation=[];contacts=[]
    for row in rows:
        if not row["runs"]:n["reject"]+=1;continue
        a,b=row["runs"];z=b["fallback"]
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
        if z["diagnostic"]:
            n["ik_denied"]+=1;fail_step[str(z["diagnostic"]["failure_index"])]+=1
            n["ik_previously_safe"]+=int(v.safe(a))
            pure=not a["collision"] and a["released"] and a["gap"]<.05 and len(a["rest"])==50 and all(load>.1 and speed<=.01 for load,speed in a["rest"])
            n["pure_clearance_ik"]+=int(pure);n["pure_clearance_rescued"]+=int(pure and v.safe(b))
            n["ik_previously_collision"]+=int(a["collision"])
            n["ik_safe_base"]+=int(v.safe(a));n["ik_safe_prefix"]+=int(v.safe(b))
            cases.append(dict(args=row["args"],diag=z,delta=delta,base_safe=v.safe(a),prefix_safe=v.safe(b),
               base_gap_mm=1000*a["gap"],prefix_gap_mm=1000*b["gap"],pure_clearance=pure,
               original=a["withdrawal"],actual=b["withdrawal"]))
        if z["status"]=="admitted":
            w=b["withdrawal"]
            n["motion"]+=1;n["motion_complete"]+=int(w["status"]=="completed")
            n["motion_collision"]+=int(w["first_swept_collision"] is not None)
            n["motion_jaw_object_contact"]+=int(w["jaw_object_contact_steps"]>0)
            separation.append(1000*(b["gap"]-a["gap"]))
    return dict(n=len(rows),counts=dict(n),status=dict(status),failure_waypoint=dict(fail_step),cases=cases,
        motion_delta_gap_mm=dict(n=len(separation),min=min(separation,default=None),
        median=float(np.median(separation)) if separation else None,max=max(separation,default=None)))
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
