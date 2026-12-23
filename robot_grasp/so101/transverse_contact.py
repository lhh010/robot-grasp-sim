"""Opt-in hand-frame transverse pick offset with read-only contact measurement."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj
from robot_grasp.so101 import pick_height as ph
from robot_grasp.robots.robot_adapter import rotation

fp,ret,yaw=ph.fp,ph.ret,ph.yaw
DELTAS=(-.002,.002)
SEEDS={"replay":(5720100,5720101),"dev":tuple(range(5771000,5771004)),
       "holdout":tuple(range(5770100,5770112))}
WINDOWS=("acquisition","carry_entry")

def axis(arm,heading):
    v=(rotation(heading)@arm.frame)[:,0]
    if abs(v[2])>1e-10 or not np.isclose(np.linalg.norm(v),1.):
        raise ValueError("not horizontal hand X")
    return v

def oriented_normal(frame,jaw_first,hand_rotation):
    return hand_rotation.T@np.asarray(frame[:3])*(1 if jaw_first else -1)

def footprint(e):
    m,d=e.m,e.d
    R=d.xmat[e.arm.hand].reshape(3,3)
    pts=[[],[]];w=np.empty(6)
    for i,c in enumerate(d.contact):
        a,b=map(int,c.geom)
        if a<0 or b<0 or c.efc_address<0:continue
        jaw_first=b in e.parts
        cup,jaw=(b,a) if jaw_first else (a,b)
        body=int(m.geom_bodyid[jaw])
        if cup not in e.parts or body not in e.arm.fingers:continue
        mj.mj_contactForce(m,d,i,w)
        f=float(w[0])
        if f<=.01:continue
        local=d.xmat[body].reshape(3,3).T@(c.pos-d.xpos[body])
        geomlocal=d.geom_xmat[jaw].reshape(3,3).T@(c.pos-d.geom_xpos[jaw])
        k=e.arm.fingers.index(body)
        pts[k].append(dict(jaw_geom=jaw,cup_geom=cup,N=f,x_mm=1000*float(local[0]),
          z_mm=1000*float(local[2]),margin_mm=1000*float(m.geom_size[jaw,0]-abs(geomlocal[0])),
          normal=oriented_normal(c.frame,jaw_first,R).tolist()))
    return pts

class Trial(ret.RetentionTrial):
    def reset(self,*a,**kw):
        super().reset(*a,**kw)
        self.contact_windows={k:[] for k in WINDOWS}
    def measure(self):
        super().measure()
        if self.acquired is None or self.phase not in ret.PRE_RELEASE or self.tick%5:return
        keys=[]
        if len(self.contact_windows["acquisition"])<10:keys.append("acquisition")
        if self.phase=="carry" and len(self.contact_windows["carry_entry"])<10:keys.append("carry_entry")
        if not keys:return
        p=dict(tick=self.tick,phase=self.phase,points=footprint(self))
        for k in keys:self.contact_windows[k].append(p)

def rebuild(probe,action,row,stock,delta):
    probe.action=yaw.old.offset.decode(action)
    probe.wrist_deg=row["yaw_deg"]
    x,y=probe.pick_pose()[0]+np.asarray(row["shift_m"])
    h,heading,(dx,dy)=probe.grasp_geometry()
    v=axis(probe.arm,heading)*delta
    p=dict(stock)
    xyz=(x+dx,y+dy,.159);pick=(x+v[0],y+v[1],h);lift=(x,y,.159)
    info=dict(delta_mm=1000*delta,world_shift_mm=(1000*v).tolist(),height_mm=1000*h)
    try:
        lower,_=ph.stage(probe,p["approach"][-1],xyz,pick,heading,len(p["lower"]))
        close=np.repeat(lower[-1:,:],len(p["close"]),axis=0)
        up,join=ph.stage(probe,close[-1],pick,lift,heading,len(p["lift"]),p["lift"][-1])
    except ValueError as e:
        if str(e).startswith("IK at") or str(e)=="lift branch mismatch":return None,dict(info,reject=str(e))
        raise
    changes=dict(lower=lower,close=close,lift=up)
    path=tuple((k,changes.get(k,q)) for k,q in stock)
    if any(np.any(q<probe.arm.lo-1e-8) or np.any(q>probe.arm.hi+1e-8) for _,q in path):
        return None,dict(info,reject="joint limit")
    assert all(np.array_equal(dict(path)[k],p[k]) for k in ph.UNCHANGED)
    gap=max(float(np.max(np.abs(a[1][-1]-b[1][0]))) for a,b in zip(path,path[1:]))
    if gap>1e-12:return None,dict(info,reject="path junction",junction_max_rad=gap)
    for _,q in path:q.flags.writeable=False
    return path,dict(info,join_gap_rad=join,junction_max_rad=gap,path=yaw.old.digest(path))

def lane(env,*args):
    l=ret.lane(env,*args)
    if l["attempted"]:l["contact_windows"]=env.contact_windows
    return l

def key(delta):return "minus" if delta<0 else "plus"

def run_one(item,weights,split,deltas):
    mode="holdout" if split in ("replay","holdout") else "dev"
    if split=="replay":plain=ret.run_one(item,weights,mode)
    original=yaw.plan;ctx={};checks={}
    def plan(probe,*a,**kw):
        ctx["probe"]=probe
        return original(probe,*a,**kw)
    def capture(env,c,s,est,action,name,k,rows,paths):
        if name=="baseline":ctx["baseline"]=k
        if name=="extension" and k is not None and ctx.get("baseline") is None:
            probe=ctx["probe"];stock=paths[k];row=rows[k]
            ctx.update(args=(env,c,s,est,action),key=k,row=row)
            if split=="replay":
                z,_=rebuild(probe,action,row,stock,0.)
                if z is None or yaw.old.digest(z)!=row["path"]:raise RuntimeError("zero rebuild mismatch")
            for delta in deltas:
                path,info=rebuild(probe,action,row,stock,delta)
                checks[key(delta)]=info
                if path is not None and ph.gate(probe,path,info):ctx[key(delta)]=path
        return lane(env,c,s,est,action,name,k,rows,paths)
    with patch.object(yaw.gap,"ApproachTrial",Trial),patch.object(yaw,"plan",plan),patch.object(yaw,"lane",capture):
        full=ret.prior.compact(yaw.job(item,weights,mode))
        if split=="replay":
            old=dict(full,lanes={k:{n:v for n,v in l.items() if n!="contact_windows"} for k,l in full["lanes"].items()})
            if old!=plain:raise RuntimeError("observer changes baseline")
            full["plain_exact"]=True
        status={}
        for delta in deltas:
            name=key(delta);status[name]="blocked" if name in checks else "not new extension"
            if name in ctx:
                k=ctx["key"];path=ctx[name];row=dict(ctx["row"],path=yaw.old.digest(path))
                full["lanes"][name]=lane(*ctx["args"],name,k,{k:row},{k:path})
                status[name]="executed"
            else:full["lanes"][name]=dict(full["lanes"]["extension"],mode=name)
        full.update(transverse_status=status,transverse_checks=checks)
    full["lanes"]={k:fp.compact_lane(l) for k,l in full["lanes"].items()}
    return full

def contact_summary(l):
    res={}
    for window in WINDOWS:
        frames=l.get("contact_windows",{}).get(window,[])
        sides=[]
        for k in range(2):
            values=[]
            for row in frames:
                pts=row["points"][k]
                if not pts:continue
                weights=[p["N"] for p in pts]
                values.append([np.average([p[n] for p in pts],weights=weights) for n in ("x_mm","z_mm","margin_mm")]
                             +np.average([p["normal"] for p in pts],weights=weights,axis=0).tolist())
            sides.append(dict(valid=len(values),median=np.median(values,axis=0).tolist() if len(values)>=5 else None))
        res[window]=sides
    return res

def matched(a,b,delta):
    aa,bb=contact_summary(a),contact_summary(b)
    changes={}
    for w in WINDOWS:
        changes[w]=[]
        for k in range(2):
            x,y=aa[w][k]["median"],bb[w][k]["median"]
            changes[w].append(None if x is None or y is None else (np.asarray(y)-x).tolist())
    hit=all(changes[w][1] is not None and changes[w][1][0]*np.sign(-delta)>=.5 for w in WINDOWS)
    return dict(stock=aa,shifted=bb,change=changes,hit=bool(hit))

def summary(rows,split,deltas):
    want={(c.name,s) for c in yaw.old.CASES for s in SEEDS[split] if split!="replay" or c.name=="left_near_square"}
    if len(rows)!=len(want) or {(r["case"],r["seed"]) for r in rows}!=want:raise ValueError("incomplete cohort")
    counts={};pairs={key(d):[] for d in deltas};overall={n:Counter() for n in ("baseline","extension",*pairs)}
    for r in rows:
        d=counts.setdefault(r["case"],{n:Counter() for n in overall})
        for n,c in d.items():
            l=r["lanes"][n]
            s=dict(n=1,attempted=l["attempted"],strict=l["strict_body_clean"],collision=bool(l.get("collision")),damage=bool(l.get("damage")),
                   neighbor=bool(l.get("neighbor")),early=bool(l.get("early_mug_contact")),loss=l.get("chronology",{}).get("both") is not None)
            if n in pairs:
                stock=r["lanes"]["extension"];execution=r["transverse_status"][n]
                s.update(executed=execution=="executed",blocked=execution=="blocked",
                     rescue=l["strict_body_clean"] and not stock["strict_body_clean"],
                     regression=stock["strict_body_clean"] and not l["strict_body_clean"])
                for flag in ("collision","damage","neighbor","early_mug_contact"):
                    s["new_"+flag]=bool(l.get(flag)) and not bool(stock.get(flag))
                if execution=="executed":
                    p=matched(stock,l,next(d for d in deltas if key(d)==n));s["hit"]=p["hit"]
                    pairs[n].append(dict(case=r["case"],seed=r["seed"],**p))
            c.update(s);overall[n].update(s)
    admitted=[]
    if split=="dev":
        for n in pairs:
            s=overall[n]
            if s["executed"]>=4 and 4*s["hit"]>=3*s["executed"] and not any(s[x] for x in
                ("regression","new_collision","new_damage","new_neighbor","new_early_mug_contact")):admitted.append(n)
        admitted.sort(key=lambda n:(-overall[n]["rescue"],-overall[n]["hit"],n))
    return dict(scores=counts,overall=overall,matched=pairs,chosen=admitted[0] if admitted else None)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--chosen",choices=("minus","plus"));p.add_argument("--read",type=Path,nargs="+");a=p.parse_args()
    if (a.split=="holdout")!=(a.chosen is not None):p.error("holdout requires frozen dev choice; otherwise no choice")
    deltas=DELTAS if a.chosen is None else tuple(d for d in DELTAS if key(d)==a.chosen)
    a.out.mkdir(parents=True,exist_ok=True)
    if a.read:rows=[r for f in a.read for r in yaw.old.read(f)]
    else:
        with np.load(yaw.base.OUT/"actors.npz",allow_pickle=False) as f:fn=partial(run_one,weights=dict(f),split=a.split,deltas=deltas)
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(fn,[(c,s) for s in SEEDS[a.split] for c in yaw.old.CASES
                if a.split!="replay" or c.name=="left_near_square"]))
        yaw.base.write_json(a.out/"rows.json",rows)
    yaw.base.write_json(a.out/"summary.json",summary(rows,a.split,deltas))
if __name__=="__main__":main()
