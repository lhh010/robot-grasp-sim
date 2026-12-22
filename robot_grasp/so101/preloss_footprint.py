"""Frozen sensor-shadow and contact footprint on optical terminal-yaw routes."""
import argparse
from base64 import b64encode,b64decode
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from struct import Struct
from unittest.mock import patch
import mujoco as mj
import numpy as np
from robot_grasp.so101 import retention_chronology as ret,preloss_shadow as shadow

yaw=ret.yaw
SEEDS={"replay":(5720100,5720101),"dev":(5751000,5751001),"holdout":tuple(range(5750100,5750112))}
# two slide positions, two velocities (0.1 mm/s), two local contact z, two edge margins,
# two toe fractions, three hand-relative cup coordinates, rotation from acquisition
TRUTH=Struct("<14h")
MISSING=-32768

def quant(v,unit):
    return MISSING if v is None else int(np.clip(round(float(v)/unit),-32767,32767))

def footprint(e):
    m,d=e.m,e.d
    force=np.zeros(2);zsum=np.zeros(2);toe=np.zeros(2);margin=[None,None]
    w=np.empty(6)
    for i,c in enumerate(d.contact):
        a,b=map(int,c.geom)
        if b in e.parts:a,b=b,a
        body=int(m.geom_bodyid[b])
        if a not in e.parts or body not in e.arm.fingers or c.efc_address<0:continue
        mj.mj_contactForce(m,d,i,w)
        f=float(w[0])
        if f<=.01:continue
        k=e.arm.fingers.index(body)
        local=d.xmat[body].reshape(3,3).T@(c.pos-d.xpos[body])
        geomlocal=d.geom_xmat[b].reshape(3,3).T@(c.pos-d.geom_xpos[b])
        edge=float(m.geom_size[b,2]-geomlocal[2])
        force[k]+=f;zsum[k]+=f*local[2];toe[k]+=f*(b==e.toe[k])
        margin[k]=edge if margin[k] is None else min(margin[k],edge)
    z=[zsum[k]/force[k] if force[k]>0 else None for k in range(2)]
    frac=[toe[k]/force[k] if force[k]>0 else None for k in range(2)]
    return z,margin,frac

class FootprintTrial(ret.RetentionTrial):
    def reset(self,*a,**kw):
        super().reset(*a,**kw)
        self.sensor=bytearray();self.truth=bytearray();self.first_tick=None;self.end_tick=None
        self.toe=[max((g for g in range(self.m.ngeom) if self.m.geom_bodyid[g]==body and self.m.geom_contype[g]),
                      key=lambda g:self.m.geom_pos[g,2]) for body in self.arm.fingers]

    def measure(self):
        super().measure()
        if self.acquired is None or self.phase not in ret.PRE_RELEASE:return
        self.end_tick=self.tick
        if self.tick%5:return
        if self.first_tick is None:self.first_tick=self.tick
        if self.first_tick+5*(len(self.sensor)//shadow.PACK.size)!=self.tick:
            raise RuntimeError("non-contiguous sampling")
        s=self.last_state
        self.sensor.extend(shadow.pack(s["load_N"],s["gap_m"],s["slip_m_s"],self.phase))
        z,margin,frac=footprint(self)
        R=np.array(self.acquired["solver_cup_rot_hand"]).T@np.array(s["solver_cup_rot_hand"])
        deg=float(np.rad2deg(np.arccos(np.clip((np.trace(R)-1)/2,-1,1))))
        v=[quant(x,1e-5) for x in s["slide_post"]]+[quant(x,1e-4) for x in s["slide_velocity_post"]]
        v += [quant(x,1e-5) for x in z+margin]+[quant(x,.001) for x in frac]
        v += [quant(x,1e-5) for x in s["solver_cup_in_hand_m"]]+[quant(deg,.1)]
        self.truth.extend(TRUTH.pack(*v))

    def record_footprint(self):
        return dict(start=self.first_tick,end=self.end_tick,sensor=b64encode(self.sensor).decode(),
                    truth=b64encode(self.truth).decode(),toe_geom=self.toe)

def pick_other(probe,rows,paths,key):
    if key is None:return None,"no selected route"
    if key not in rows or probe is None:return None,"no box candidate pool"
    ref=rows[key]
    for extra in (False,True):
        pool={k:r for k,r in rows.items() if (abs(r["yaw_deg"])>10)==extra
              and k!=key and r["offset_mm"]==ref["offset_mm"] and r["yaw_deg"]!=ref["yaw_deg"]}
        for k,r in yaw.choose(pool,extra):
            if k not in paths:continue
            later=yaw.Check(probe).later(paths[k])
            if all(x[0]>=yaw.wrist.MIN_MM for x in later.values()):
                return k,None
    return None,"no other same-offset prechecked yaw"

def strip_footprint(row):
    return dict(row,lanes={k:{n:v for n,v in l.items() if n!="footprint"} for k,l in row["lanes"].items()
                           if k!="alternative"})

def compact_lane(l):
    if not l["attempted"]:return l
    r=l["retention"];c=ret.chronology(l)
    # Keep exact legacy score, event tick/phase and damage point, not v062 dense duplicate trace.
    out={k:v for k,v in l.items() if k not in ("trace","retention")}
    out.update(chronology=c,acquired_tick=None if r["acquired"] is None else r["acquired"]["tick"],
               onset_phase=None if r["loss"]["either"]["confirmed"] is None else r["loss"]["either"]["confirmed"]["onset"]["phase"],
               damage_event=r["damage"],legacy_first=l["trace"]["first"])
    return out

def run_one(item,weights,split):
    mode="holdout" if split in ("replay","holdout") else "dev"
    if split=="replay":
        plain=ret.run_one(item,weights,"replay")
    original_plan=yaw.plan
    context={}
    def plan(probe,*a,**kw):
        context["probe"]=probe
        return original_plan(probe,*a,**kw)
    def capture(env,c,s,est,action,name,key,rows,paths):
        # Select alternate before first chosen route is executed, without scores.
        if key is not None and "other" not in context:
            other,reason=pick_other(context.get("probe"),rows,paths,key)
            context.update(other=other,reason=reason,args=(env,c,s,est,action),rows=rows,paths=paths)
        l=ret.lane(env,c,s,est,action,name,key,rows,paths)
        if l["attempted"]:l["footprint"]=env.record_footprint()
        return l
    with patch.object(yaw.gap,"ApproachTrial",FootprintTrial),patch.object(yaw,"plan",plan),patch.object(yaw,"lane",capture):
        full=ret.prior.compact(yaw.job(item,weights,mode))
        if context.get("other") is not None:
            k=context["other"];path=context["paths"][k]
            assert yaw.old.digest(path)==context["rows"][k]["path"]
            l=ret.lane(*context["args"],"alternative",k,context["rows"],context["paths"])
            l["footprint"]=context["args"][0].record_footprint()
            full["lanes"]["alternative"]=l
    if split=="replay":
        check=strip_footprint(full);check["plain_exact"]=True
        if check!=plain:raise RuntimeError("observer changed original candidates or scores")
        full["plain_exact"]=True
    full["alternative_status"]="executed" if "alternative" in full["lanes"] else context.get("reason","no selected route")
    full["lanes"]={k:compact_lane(l) for k,l in full["lanes"].items()}
    return full

def packets(l):
    f=l["footprint"]
    a=list(shadow.PACK.iter_unpack(b64decode(f["sensor"],validate=True)))
    b=list(TRUTH.iter_unpack(b64decode(f["truth"],validate=True)))
    if len(a)!=len(b):raise ValueError("sample mismatch")
    return a,b

def loss_tick(l,kind="either"):
    c=l["chronology"]
    if not c.get("armed") or c.get("both") is None or c.get("first_desk") is None:return None
    if c["both"]["confirmation"]>=c["first_desk"]:return None
    x=c.get(kind)
    return x["onset"] if x else None

def warnings(l,kind):
    f=l["footprint"];a,_=packets(l);loss=loss_tick(l,kind)
    if not a:return None
    desk=l["chronology"].get("first_desk")
    out={}
    for d in shadow.DELAYS:
        alerts=[shadow.first_alerts(f["start"],f["end"],a,s,d) for s in shadow.SHIFTS]
        out[str(2*d)]={k:[shadow.bucket(x[k],loss,desk) for x in alerts] for k in shadow.SIGNALS}
    return out

def paired_window(fail,good):
    onset=loss_tick(fail)
    if onset is None:return None
    def frames(l):
        p,t=packets(l);start=l["footprint"]["start"]
        return {start+5*i:(a,b) for i,(a,b) in enumerate(zip(p,t))} if start is not None else {}
    a,b=frames(fail),frames(good)
    ticks=[t for t in sorted(a.keys()&b.keys()) if onset-100<=t<=onset-10 and a[t][0][-1]>>2==b[t][0][-1]>>2]
    if len(ticks)<10:return None
    def med(idx,source):
        vals=[source[t][1][idx] for t in ticks if source[t][1][idx]!=MISSING]
        return float(np.median(vals)) if len(vals)>=10 else None
    names=["slide_l","slide_r","vel_l","vel_r","contact_z_l","contact_z_r","edge_l","edge_r",
           "toe_l","toe_r","cup_x","cup_y","cup_z","rotation"]
    return dict(n=len(ticks),ticks=[ticks[0],ticks[-1]],onset=onset,
                failed={n:med(i,a) for i,n in enumerate(names)},clean={n:med(i,b) for i,n in enumerate(names)})

def summary(rows,split):
    wanted={(c.name,s) for s in SEEDS[split] for c in yaw.old.CASES if split!="replay" or c.name=="left_near_square"}
    if len(rows)!=len(wanted) or {(r["case"],r["seed"]) for r in rows}!=wanted:raise ValueError("incomplete cohort")
    counts={};audit={};pairs=[];coverage=Counter();unique={}
    for row in rows:
        d=counts.setdefault(row["case"],{k:Counter() for k in ("baseline","extension","alternative")})
        for name,l in row["lanes"].items():
            if name not in d:continue
            x=d[name];x.update(n=1,attempted=l["attempted"],strict=l["strict_body_clean"],collision=bool(l.get("collision")),
               damage=bool(l.get("damage")),neighbor=bool(l.get("neighbor")))
            if not l["attempted"] or (name=="baseline" and row.get("baseline")==row.get("extension")):continue
            cov=coverage;cov["executed"]+=1
            p,_=packets(l);cov["samples"]+=len(p);cov["slip_missing"]+=sum(a[3]==shadow.INVALID for a in p)
            for kind in ("either","both"):
                target=loss_tick(l,kind) is not None;clean=bool(l["strict_body_clean"]) and not target
                group="target" if target else "clean" if clean else "other"
                unique.setdefault(group,set()).add(row["seed"])
                if not p:cov["no_packets"]+=int(kind=="either");continue
                for dt,rules in warnings(l,kind).items():
                    for rule,buckets in rules.items():
                        q=audit.setdefault(kind,{}).setdefault(name,{}).setdefault(dt,{}).setdefault(rule,Counter())
                        q[group]+=1
                        timely=[b=="timely" for b in buckets];alert=any(b!="silent" for b in buckets)
                        q.update(timely_any=target and any(timely),timely_both=target and all(timely),
                                 false_clean=clean and alert,alert_other=group=="other" and alert)
                        for shift,b in zip(shadow.SHIFTS,buckets):q[f"{group}_p{2*shift}_{b}"]+=1
        if "alternative" not in row["lanes"]:coverage[row["alternative_status"]]+=1;continue
        coverage["alternatives"]+=1
        a=row["lanes"]["extension"];b=row["lanes"]["alternative"]
        if not a["attempted"]:continue
        for x,y,role in ((a,b,"extension_loses"),(b,a,"alternative_loses")):
            if y["strict_body_clean"] and loss_tick(x) is not None:
                w=paired_window(x,y)
                pairs.append(dict(case=row["case"],seed=row["seed"],role=role,window=w,
                                  failed_path=x["path"],clean_path=y["path"]))
    return dict(scores=counts,warnings=audit,coverage=coverage,paired=pairs,unique={k:len(v) for k,v in unique.items()})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--read",type=Path,nargs="+")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.read:rows=[r for f in a.read for r in yaw.old.read(f)]
    else:
        with np.load(yaw.base.OUT/"actors.npz",allow_pickle=False) as f:fn=partial(run_one,weights=dict(f),split=a.split)
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(fn,[(c,s) for s in SEEDS[a.split] for c in yaw.old.CASES
                        if a.split!="replay" or c.name=="left_near_square"]))
        yaw.base.write_json(a.out/"rows.json",rows)
    yaw.base.write_json(a.out/"summary.json",summary(rows,a.split))

if __name__=="__main__":main()
