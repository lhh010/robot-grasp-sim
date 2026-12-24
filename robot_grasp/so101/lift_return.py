"""Fixed pickup, one bounded delayed lateral return; diagnostic only."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import mujoco as mj
import numpy as np
from robot_grasp.so101 import transverse_contact as tc
ph,fp,ret,yaw=tc.ph,tc.fp,tc.ret,tc.yaw
DELTA=-.002
DT=.002
SEEDS={"replay":(5720100,5720101),"dev":tuple(range(5781000,5781004)),
       "holdout":tuple(range(5780100,5780112))}
LANES=("baseline","extension","diagonal","late")
FLAGS=("collision","damage","neighbor","early_mug_contact")

def smooth(u):return u*u*(3-2*u)
def fraction(u):
    r=np.clip((np.asarray(u)-1/3)/(2/3),0,1)
    return smooth(r)
def tcp(m,d,arm):
    return d.xpos[arm.hand]+d.xmat[arm.hand].reshape(3,3)@arm.tcp

class Trial(tc.Trial):
    def reset(self,*a,**kw):
        super().reset(*a,**kw)
        self.return_prefix_hash=hashlib.sha256();self.return_close=deque(maxlen=10);self.return_lift=[];self.return_carry_tick=None
        self.state_spec=mj.mjtState.mjSTATE_INTEGRATION
        self.integration=np.empty(mj.mj_stateSize(self.m,self.state_spec))
    def measure(self):
        super().measure()
        if self.phase in ("approach","lower","close"):
            mj.mj_getState(self.m,self.d,self.integration,self.state_spec)
            self.return_prefix_hash.update(self.integration.tobytes())
            self.return_prefix_hash.update(json.dumps(self.step_state,sort_keys=True,separators=(",",":")).encode())
            if self.phase=="close" and self.tick%5==0:
                self.return_close.append(dict(tick=self.tick,load_N=self.force.tolist(),points=tc.footprint(self)))
        if self.phase=="lift":
            self.return_lift.append(dict(tick=self.tick,tcp_m=tcp(self.m,self.d,self.arm).tolist(),
                    load_N=self.force.tolist(),effort=self.step_state["effort"],q=self.step_state["command_q"],
                    qd=self.step_state["command_qd"]))
        if self.phase=="carry" and self.return_carry_tick is None:self.return_carry_tick=self.tick
    def profile(self):
        return dict(prefix=self.return_prefix_hash.hexdigest(),close=list(self.return_close),
                    first_lift=self.return_lift[0]["tick"] if self.return_lift else None,carry_entry=self.return_carry_tick,
                    full_lift_ticks=len(self.return_lift))

def kmetrics(x,axis):
    x=np.asarray(x)
    if len(x)<3:return None
    lateral=(x-x[0])@axis*1000
    vel=np.diff(lateral)/DT;acc=np.diff(vel)/DT
    starts=np.flatnonzero(lateral>=.05)
    return dict(peak_abs_mm_s=float(np.max(np.abs(vel))),peak_abs_mm_s2=float(np.max(np.abs(acc))),
                first_005cm_index=int(starts[0]) if len(starts) else None,
                lateral_end_mm=float(lateral[-1]),z_start_mm=float(x[0,2]*1000),z_end_mm=float(x[-1,2]*1000))

def motion(probe,path,axis):
    ck=yaw.Check(probe);arr=[]
    for q in dict(path)["lift"]:
        ck.position(q,yaw.W);arr.append(tcp(probe.m,ck.d,probe.arm))
    q=np.asarray(dict(path)["lift"]);vel=np.diff(q,axis=0)/DT
    info=kmetrics(arr,axis)
    info.update(first_q=q[0].tolist(),last_q=q[-1].tolist(),
                first_qd=vel[0].tolist(),last_qd=vel[-1].tolist(),
                peak_abs_qd_rad_s=float(np.max(np.abs(vel))),samples=len(q))
    return np.asarray(arr),info

def rebuild(probe,action,row,stock,diag):
    probe.action=yaw.old.offset.decode(action);probe.wrist_deg=row["yaw_deg"]
    x,y=probe.pick_pose()[0]+np.asarray(row["shift_m"]);h,heading,_=probe.grasp_geometry()
    axis=tc.axis(probe.arm,heading);v=axis*DELTA
    p=dict(diag);s=dict(stock);q=p["lift"][0].copy();way=[q.copy()]
    info=dict(delta_mm=DELTA*1000,axis=axis.tolist(),height_mm=h*1000,profile="ease-progress one-third then smoothstep")
    try:
        for i,u in enumerate(np.linspace(0,1,30)[1:],1):
            target=np.array([x,y,h+(.159-h)*u])+v*(1-fraction(u))
            q=probe.arm.solve(target,heading,q)
            if i==29:
                join=float(np.max(np.abs(q-s["lift"][-1])))
                if join>.005:return None,dict(info,reject="lift branch mismatch",join_gap_rad=join)
                q=s["lift"][-1].copy()
            way.append(q.copy())
    except ValueError as e:
        if str(e).startswith("IK at"):return None,dict(info,reject=str(e))
        raise
    up=ph.interpolate(way,len(p["lift"]))
    path=tuple((k,up if k=="lift" else a) for k,a in diag)
    assert all(np.array_equal(dict(path)[k],p[k]) for k in p if k!="lift")
    if np.any(up<probe.arm.lo-1e-8) or np.any(up>probe.arm.hi+1e-8):return None,dict(info,reject="joint limit")
    gap=max(float(np.max(np.abs(a[1][-1]-b[1][0]))) for a,b in zip(path,path[1:]))
    if gap>1e-12:return None,dict(info,reject="path junction",junction_max_rad=gap)
    prev,before=motion(probe,diag,axis);new,after=motion(probe,path,axis)
    maxz=float(1000*np.max(np.abs(new[:,2]-prev[:,2])))
    info.update(join_gap_rad=join,junction_max_rad=gap,command_diag=before,command_late=after,
                command_z_max_difference_mm=maxz,path=yaw.old.digest(path))
    if maxz>.3:return None,dict(info,reject="command height difference")
    up.flags.writeable=False
    return path,info

def lane(env,*args):
    l=tc.lane(env,*args)
    if l["attempted"]:l["return_trace"]=env.profile()
    return l

def attach_motion(l,env,axis):
    if not l["attempted"]:return
    trace=l["return_trace"]
    trace["actual"]=kmetrics([s["tcp_m"] for s in env.return_lift],axis)
    trace["lift_samples"]=env.return_lift[::5]
    if env.return_lift and (len(env.return_lift)-1)%5:trace["lift_samples"].append(env.return_lift[-1])

def run_one(item,weights,split):
    mode="holdout" if split in ("replay","holdout") else "dev"
    original=yaw.plan;ctx={};checks={}
    def plan(probe,*a,**kw):ctx["probe"]=probe;return original(probe,*a,**kw)
    def capture(env,c,s,est,action,name,k,rows,paths):
        if name=="baseline":ctx["baseline"]=k
        if name=="extension" and k is not None and ctx.get("baseline") is None:
            probe=ctx["probe"];stock=paths[k];row=rows[k]
            ctx.update(args=(env,c,s,est,action),key=k,row=row)
            diag,info=tc.rebuild(probe,action,row,stock,DELTA);checks["diagonal"]=info
            if diag is not None:
                if ph.gate(probe,diag,info):ctx["diagonal"]=diag
                late,li=rebuild(probe,action,row,stock,diag);checks["late"]=li
                if late is not None and ph.gate(probe,late,li):ctx["late"]=late
        return lane(env,c,s,est,action,name,k,rows,paths)
    with patch.object(yaw.gap,"ApproachTrial",Trial),patch.object(yaw,"plan",plan),patch.object(yaw,"lane",capture):
        full=ret.prior.compact(yaw.job(item,weights,mode));status={}
        for name in ("diagonal","late"):
            status[name]="blocked" if "diagonal" in checks else "not new extension"
            if name in ctx:
                k=ctx["key"];path=ctx[name];row=dict(ctx["row"],path=yaw.old.digest(path))
                l=lane(*ctx["args"],name,k,{k:row},{k:path})
                attach_motion(l,ctx["args"][0],np.asarray(checks["diagonal"]["world_shift_mm"])/-2.)
                full["lanes"][name]=l;status[name]="executed"
            else:full["lanes"][name]=dict(full["lanes"]["extension"],mode=name)
        full.update(return_status=status,return_checks=checks)
    full["lanes"]={k:fp.compact_lane(l) for k,l in full["lanes"].items()}
    a,b=(full["lanes"][n].get("return_trace",{}) for n in ("diagonal","late"))
    if all(status[n]=="executed" for n in ("diagonal","late")):
        parity=a["prefix"]==b["prefix"] and a["close"]==b["close"] and a["first_lift"]==b["first_lift"]
        if not parity:raise RuntimeError("shifted prelift parity failed")
        full["prefix_exact"]=True
    return full

def summary(rows,split):
    want={(c.name,s) for c in yaw.old.CASES for s in SEEDS[split] if split!="replay" or c.name=="left_near_square"}
    if len(rows)!=len(want) or {(r["case"],r["seed"]) for r in rows}!=want:raise ValueError("incomplete cohort")
    counts={};overall={n:Counter() for n in LANES};pairs=[]
    for r in rows:
        d=counts.setdefault(r["case"],{n:Counter() for n in LANES})
        stock=r["lanes"]["extension"]
        for n,c in d.items():
            l=r["lanes"][n]
            s=dict(n=1,attempted=l["attempted"],strict=l["strict_body_clean"],loss=l.get("chronology",{}).get("both") is not None)
            s.update({f:bool(l.get(f)) for f in FLAGS})
            if n in ("diagonal","late"):
                status=r["return_status"][n];s.update(executed=status=="executed",blocked=status=="blocked",
                    rescue=l["strict_body_clean"] and not stock["strict_body_clean"],
                    regression=stock["strict_body_clean"] and not l["strict_body_clean"])
                s.update({"new_"+f:bool(l.get(f)) and not bool(stock.get(f)) for f in FLAGS})
            c.update(s);overall[n].update(s)
        if all(r["return_status"][n]=="executed" for n in ("diagonal","late")):
            a,b=(r["lanes"][n] for n in ("diagonal","late"))
            if not r.get("prefix_exact"):raise ValueError("unverified prefix")
            if a["return_trace"]["first_lift"] is not None and b["return_trace"]["first_lift"] is not None:
                pairs.append(dict(case=r["case"],seed=r["seed"],diag=a["strict_body_clean"],late=b["strict_body_clean"]))
    net=sum(int(p["late"])-int(p["diag"]) for p in pairs)
    l=overall["late"]
    good=len(pairs)>=4 and net>0 and l["rescue"]>=1 and not any(l[k] for k in ("regression",*("new_"+f for f in FLAGS)))
    return dict(scores=counts,overall=overall,pairs=pairs,paired_net=net,admit=bool(good) if split=="dev" else None)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--dev-summary",type=Path);p.add_argument("--read",type=Path,nargs="+");a=p.parse_args()
    if a.split=="holdout" and (a.dev_summary is None or not json.loads(a.dev_summary.read_text())["admit"]):
        p.error("holdout requires admitted frozen development")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.read:rows=[r for f in a.read for r in yaw.old.read(f)]
    else:
        with np.load(yaw.base.OUT/"actors.npz",allow_pickle=False) as f:fn=partial(run_one,weights=dict(f),split=a.split)
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(fn,[(c,s) for s in SEEDS[a.split] for c in yaw.old.CASES
                if a.split!="replay" or c.name=="left_near_square"]))
        yaw.base.write_json(a.out/"rows.json",rows)
    yaw.base.write_json(a.out/"summary.json",summary(rows,a.split))
if __name__=="__main__":main()
