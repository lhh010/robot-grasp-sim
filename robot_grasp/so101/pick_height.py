"""Opt-in R4a fixed lower pick contact on unchanged selected extension route."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import numpy as np
from robot_grasp.so101 import preloss_footprint as fp

ret,yaw=fp.ret,fp.yaw
DELTA=-.002
SEEDS={"replay":(5720100,5720101),"dev":(5761000,5761001),"holdout":tuple(range(5760100,5760112))}
UNCHANGED=("approach","carry","place","release","retreat")


def interpolate(waypoints,n):
    t=np.linspace(0,1,n)
    s=(len(waypoints)-1)*t*t*(3-2*t)
    k=np.minimum(s.astype(int),len(waypoints)-2)
    q=np.asarray(waypoints)
    return q[k]+(s-k)[:,None]*(q[k+1]-q[k])


def stage(probe,start,xyz,end,heading,n,join=None):
    waypoints=[start.copy()];q=start.copy();join_gap=None
    for i,pt in enumerate(np.linspace(xyz,end,30)[1:]):
        q=probe.arm.solve(pt,heading,q)
        if i==28 and join is not None:
            join_gap=float(np.max(np.abs(q-join)))
            if join_gap>.005:
                raise ValueError("lift branch mismatch")
            q=join.copy()
        waypoints.append(q.copy())
    return interpolate(waypoints,n),join_gap


def rebuild(probe,action,row,stock,delta=DELTA):
    probe.action=yaw.old.offset.decode(action)
    probe.wrist_deg=row["yaw_deg"]
    x,y=probe.pick_pose()[0]+np.asarray(row["shift_m"])
    h,heading,(dx,dy)=probe.grasp_geometry()
    target=h+delta
    info=dict(stock_height_mm=1000*h,new_height_mm=1000*target,delta_mm=1000*delta)
    if not .012<=target<=.030:
        return None,dict(info,reject="height bound")
    p=dict(stock)
    xyz=(x+dx,y+dy,.159);pick=(x,y,target);lift=(x,y,.159)
    try:
        lower,_=stage(probe,p["approach"][-1],xyz,pick,heading,len(p["lower"]))
        close=np.repeat(lower[-1:,:],len(p["close"]),axis=0)
        up,join=stage(probe,close[-1],pick,lift,heading,len(p["lift"]),p["lift"][-1])
    except ValueError as e:
        if str(e).startswith("IK at") or str(e)=="lift branch mismatch":
            return None,dict(info,reject=str(e))
        raise
    changes=dict(lower=lower,close=close,lift=up)
    path=tuple((k,changes.get(k,q)) for k,q in stock)
    if any(np.any(q<probe.arm.lo-1e-8) or np.any(q>probe.arm.hi+1e-8) for _,q in path):
        return None,dict(info,reject="joint limit")
    assert all(np.array_equal(dict(path)[k],p[k]) for k in UNCHANGED)
    junction_max=max(float(np.max(np.abs(a[1][-1]-b[1][0]))) for a,b in zip(path,path[1:]))
    if junction_max>1e-12:
        return None,dict(info,reject="path junction",junction_max_rad=junction_max)
    for _,q in path:q.flags.writeable=False
    return path,dict(info,join_gap_rad=join,junction_max_rad=junction_max,path=yaw.old.digest(path))


def desk_check(checker,path):
    e=checker.e;m=e.m;desk=m.geom("desk").id
    arm=sorted({b for a,b in checker.pairs if m.body_weldid[m.geom_bodyid[b]]!=0})
    pairs=[(desk,b) for b in arm if yaw.gap.pair_matches(m,desk,b)]
    if not pairs:raise RuntimeError("missing movable desk contact pairs")
    out={}
    for phase,q in path:
        if phase in ("approach","lower"):
            indices=range(len(q));widths=(yaw.W,)
        elif phase=="close":
            indices=(len(q)-1,);widths=yaw.wrist.GAPS_M
        else:
            indices=sorted(set(range(0,len(q),10))|{len(q)-1})
            widths=(.036,.040,.048,.056,.064)
        for i in indices:
            for w in widths:
                checker.position(q[i],w)
                v=checker.minimum(pairs,i)+[w]
                if phase not in out or v[0]<out[phase][0]:out[phase]=v
    return out


def gate(probe,path,info):
    ck=yaw.Check(probe);terminal=ck.end(path);sweep=ck.sweep(path);later=ck.later(path);desk=desk_check(ck,path)
    info.update(terminal=terminal,sweep=sweep,later=later,desk=desk)
    margins={"terminal":terminal["minimum"],"box_open":min(sweep[k]["box"][0] for k in ("approach","lower")),
        "cup_open":min(sweep[k]["cup"][0] for k in ("approach","lower")),
        "later_box":min(x[0] for x in later.values()),"desk":min(x[0] for x in desk.values())}
    info["margins_mm"]=margins
    info["blocked"]=[k for k,v in margins.items() if v<1.]
    return not info["blocked"]


def lane_record(env,*args):
    l=ret.lane(env,*args)
    if l["attempted"]:l["footprint"]=env.record_footprint()
    return l


def run_one(item,weights,split):
    mode="holdout" if split in ("replay","holdout") else "dev"
    if split=="replay":
        plain=ret.run_one(item,weights,mode)
    original_plan=yaw.plan;context={}
    def plan(probe,*a,**kw):
        context["probe"]=probe
        return original_plan(probe,*a,**kw)
    def capture(env,c,s,est,action,name,key,rows,paths):
        if name=="baseline":context["baseline"]=key
        if name=="extension" and key is not None and context.get("baseline") is None:
            probe=context["probe"];stock=paths[key];row=rows[key]
            # No scored extension or pose truth used in this proposal.
            path,info=rebuild(probe,action,row,stock)
            if split=="replay":
                z,zero=rebuild(probe,action,row,stock,0.)
                info["zero_path_exact"]=z is not None and yaw.old.digest(z)==row["path"]
                if not info["zero_path_exact"]:raise RuntimeError("zero rebuild differs")
            context.update(info=info,key=key,args=(env,c,s,est,action),row=row,stock=stock)
            if path is not None and gate(probe,path,info):
                context["height_path"]=path
        return lane_record(env,c,s,est,action,name,key,rows,paths)
    with patch.object(yaw.gap,"ApproachTrial",fp.FootprintTrial),patch.object(yaw,"plan",plan),patch.object(yaw,"lane",capture):
        full=ret.prior.compact(yaw.job(item,weights,mode))
        original=full["lanes"]["extension"]
        status="not new extension"
        if "info" in context:
            status="blocked"
            if "height_path" in context:
                k=context["key"];path=context["height_path"]
                newrow=dict(context["row"],path=yaw.old.digest(path))
                full["lanes"]["height"]=lane_record(*context["args"],"height",k,{k:newrow},{k:path})
                status="executed"
        if status!="executed":
            full["lanes"]["height"]=dict(original,mode="height")
        full["height_status"]=status
        full["height_check"]=context.get("info")
    if split=="replay":
        old=fp.strip_footprint(full);old["lanes"].pop("height");old.pop("height_status");old.pop("height_check")
        if old!=plain:raise RuntimeError("stock observation changes selected lane")
        full["plain_exact"]=True
    full["lanes"]={k:fp.compact_lane(l) for k,l in full["lanes"].items()}
    return full


def early_contact(l):
    if not l["attempted"]:return None
    p,t=fp.packets(l)
    if not t:return None
    result={}
    for i,n in ((4,"contact_z_l_mm"),(5,"contact_z_r_mm"),(6,"edge_l_mm"),(7,"edge_r_mm"),
                (10,"cup_x_mm"),(11,"cup_y_mm"),(12,"cup_z_mm")):
        a=[v[i] for v in t[:10] if v[i]!=fp.MISSING]
        result[n]=float(np.median(a)*.01) if len(a)>=5 else None
    return result


def summary(rows,split):
    wanted={(c.name,s) for s in SEEDS[split] for c in yaw.old.CASES if split!="replay" or c.name=="left_near_square"}
    if len(rows)!=len(wanted) or {(r["case"],r["seed"]) for r in rows}!=wanted:raise ValueError("incomplete cohort")
    stats={};pairs=[];reject=Counter()
    for r in rows:
        rec=stats.setdefault(r["case"],{k:Counter() for k in ("baseline","extension","height","paired")})
        a,b=r["lanes"]["extension"],r["lanes"]["height"]
        n=rec["paired"];n.update(n=1,rescue=b["strict_body_clean"] and not a["strict_body_clean"],
            regression=a["strict_body_clean"] and not b["strict_body_clean"],executed=r["height_status"]=="executed",
            blocked=r["height_status"]=="blocked")
        for name in ("baseline","extension","height"):
            l=r["lanes"][name];rec[name].update(n=1,attempted=l["attempted"],strict=l["strict_body_clean"],
                damage=bool(l.get("damage")),collision=bool(l.get("collision")),neighbor=bool(l.get("neighbor")),
                early=bool(l.get("early_mug_contact")),loss=l.get("chronology",{}).get("both") is not None)
        if r["height_status"]=="blocked":
            x=r["height_check"]
            reject.update(x.get("blocked",[]) or [x.get("reject","unknown")])
        if r["height_status"]=="executed":
            pairs.append(dict(case=r["case"],seed=r["seed"],stock_path=a["path"],new_path=b["path"],
                stock_strict=a["strict_body_clean"],new_strict=b["strict_body_clean"],stock_contact=early_contact(a),new_contact=early_contact(b)))
    return dict(scores=stats,rejected=reject,executed_pairs=pairs)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--read",type=Path,nargs="+");a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.read:rows=[r for f in a.read for r in yaw.old.read(f)]
    else:
        with np.load(yaw.base.OUT/"actors.npz",allow_pickle=False) as f:fn=partial(run_one,weights=dict(f),split=a.split)
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(fn,[(c,s) for s in SEEDS[a.split] for c in yaw.old.CASES
                if a.split!="replay" or c.name=="left_near_square"]))
        yaw.base.write_json(a.out/"rows.json",rows)
    yaw.base.write_json(a.out/"summary.json",summary(rows,a.split))

if __name__=="__main__":main()
