"""Bounded causal confirmation of ambiguous carry loss; physical paired experiment."""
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
SIZES={"dev":((36,37),(47,49)), "holdout":((35,33),(41,42),(46,45),(50,52),(55,56))}
SEEDS={"dev":range(6261000,6261004), "holdout":range(6260100,6260112)}
MASSES=v.MASSES
VARIANTS=("place_bilateral","place_asymmetric","both_bilateral","both_asymmetric")
MODES=("base","withdraw","confirm")


class Detector(v.Detector):
    def __init__(self,args,variant):
        super().__init__(args,"phase")
        if variant not in VARIANTS: raise ValueError(variant)
        self.variant=variant
        self.pending=None
        self.events=[]

    def update(self,trace,lift_end,place_end):
        i=len(trace)-1
        row=trace[-1]
        if self.first is not None:
            super().update(trace,lift_end,place_end)
            return
        super().update(trace,lift_end,place_end)
        hit,self.first=self.first,None
        if self.pending is None:
            if hit is None: return
            b,gap,_=hit["signals"]
            if (not b or gap or hit["source_phase"]!=hit["phase"] or
                    (self.variant.startswith("place") and hit["phase"]!="place")):
                self.first=hit
                self.events.append(dict(candidate=hit.copy(),resolution="immediate",step=row[0]))
                return
            self.pending=hit
            return
        p=self.pending
        j=i-2
        source=trace[j] if j>=0 and self.keep[j] else None
        fresh=source is not None and source[0]>p["source_step"] and source[1]==p["phase"] and row[1]==p["phase"]
        recovered=False
        packet=None
        if fresh:
            force=np.maximum(0.,np.asarray(source[2:4])+self.noise[j])
            gap_mm=float(source[5]+self.gap[j])
            packet=dict(source_step=source[0],arrival_step=row[0],phase=source[1],force_N=force.tolist(),gap_mm=gap_mm)
            positive=(min(force)>.06 if self.variant.endswith("bilateral") else
                      min(force)>.035 and max(force)>.15)
            recovered=bool(positive and (self.ref is None or gap_mm>self.ref-3) and self.count[1]<2)
        urgent=bool(self.count[1]>=2 or row[1]!=p["phase"])
        if recovered and not urgent:
            reason="cancel_recovery"
        elif urgent:
            reason="boundary_or_gap"
        elif row[0]-p["step"]>=20:
            reason="timeout"
        else:
            return
        self.events.append(dict(candidate=p,resolution=reason,step=row[0],packet=packet))
        self.pending=None
        if reason=="cancel_recovery":
            self.count=[0,0,0]
        else:
            # Preserve the original source evidence; separate causal decision arrival.
            self.first=dict(p,step=row[0],phase=row[1],candidate_step=p["step"],confirmation=reason)

    def summary(self):
        return dict(super().summary(),variant=self.variant,events=self.events,pending=self.pending)


def replay(trace,args,variant,planned):
    det=Detector(args,variant)
    for i in range(len(trace)):
        det.update(trace[:i+1],planned["lift"],planned["place"])
    return det.summary()


class Trial(g.Trial):
    def measure_grip(self,obs,paths,mode):
        self.selection_mode=mode
        return super().measure_grip(obs,paths,"withdraw" if mode=="confirm" else mode)

    def execute(self,paths):
        if self.selection_mode=="base":
            self.mode_intervention="base"
        elif self.selection_mode=="confirm":
            self.det_carry=Detector(self.scene_args,self.variant)
        return super().execute(paths)


def simulate(args,modes,variant):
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
    trial.models=f.s.frozen();trial.args=tuple(args[1:]);trial.scene_args=args
    trial.rule="phase";trial.loss_channel="mixed";trial.variant=variant
    arm=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=modes)
    runs=arm["values"].get(key,[])
    for mode,r in zip(modes,runs):
        n=(r["first"] or {}).get("step")
        checkpoints=sorted({l.N}|({n} if n else set()))
        r["prefixes"]={str(k):r["prefixes"][k-1] for k in checkpoints}
        r["selection_mode"]=mode
    return dict(args=list(args),status=arm["status"],path=arm.get("path_hash"),depth=obs["depth_sha256"],
                model=f.s.DIGEST,modes=list(modes),variant=variant,runs=runs)


def verify(row):
    if row["status"]!="admitted":
        assert not row["runs"]
        return
    assert len(row["runs"])==len(row["modes"]) and row["path"] and row["model"]==f.s.DIGEST
    for mode,r in zip(row["modes"],row["runs"]):
        assert r["selection_mode"]==mode
        i=r["intervention"]; a=i["alarm"].copy()
        if a["first"]: a["first"]={k:x for k,x in a["first"].items() if k!="prefix"}
        trace=r["telemetry"]["trace"]
        shadow=(replay(trace,row["args"],row["variant"],i["planned"]) if mode=="confirm"
                else v.replay(r["telemetry"],row["args"],"phase",i["planned"]))
        assert a==shadow,(row["args"],mode,a,shadow)
        assert (i["abort"] is None)==(mode=="base" or a["first"] is None)
        assert r["collision"]==bool(r["contacts_bad"])
        if i["abort"] is not None:
            assert i["abort"]["step"]==a["first"]["step"]
            assert all(t["step"]>i["abort"]["step"] for t in i["command"].values())
            assert not r["success"]
        if mode=="confirm":
            for event in a["events"]:
                p=event["candidate"]
                assert 0<=event["step"]-p["step"]<=20
                if event["resolution"]=="cancel_recovery":
                    x=event["packet"]
                    assert x["source_step"]>p["source_step"] and x["arrival_step"]==event["step"]
                    assert x["arrival_step"]-x["source_step"]==20
    for a,b in zip(row["runs"],row["runs"][1:]):
        for k in ("first","prefixes","forces","boundary","steps","decisions","mass","inertia","stop"):
            assert a[k]==b[k],k
        changes=[j["intervention"]["abort"]["step"] for j in (a,b) if j["intervention"]["abort"]]
        end=min(changes,default=10**9)
        assert [x for x in a["telemetry"]["trace"] if x[0]<=end]==[x for x in b["telemetry"]["trace"] if x[0]<=end],row["args"]


def jobs(split):
    return [(split,shape,w,h,seed,mass) for shape in c.ARMS for w,h in SIZES[split] for seed in SEEDS[split] for mass in MASSES]


def shard(task):
    split,shape,i,j,out,modes,variant=task
    w,h=SIZES[split][i]
    rows=[simulate((split,shape,w,h,seed,mass),modes,variant) for seed in SEEDS[split][j:j+2] for mass in MASSES]
    for row in rows: verify(row)
    fname=out/shape/f"{i}-{j:02}.json.xz"
    temp=fname.with_suffix(".tmp")
    temp.write_bytes(lzma.compress(c.canonical(rows),preset=4));temp.replace(fname)
    print(split,shape,i,j,"complete",flush=True)


def load(out,split):
    rows=[r for shape in c.ARMS for p in sorted((out/shape).glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    keys=[tuple(r["args"]) for r in rows]
    assert len(keys)==len(set(keys))==len(jobs(split)) and set(keys)==set(jobs(split))
    for row in rows: verify(row)
    return rows


def collect(split,out,modes,variant,workers):
    tasks=[]
    for shape in c.ARMS:
        (out/shape).mkdir(parents=True,exist_ok=True)
        for i in range(len(SIZES[split])):
            for j in range(0,len(SEEDS[split]),2):
                p=out/shape/f"{i}-{j:02}.json.xz"
                if p.exists():
                    rows=json.loads(lzma.decompress(p.read_bytes()))
                    assert len(rows)==12
                    for row in rows:
                        verify(row);assert row["modes"]==list(modes) and row["variant"]==variant
                    continue
                tasks.append((split,shape,i,j,out,modes,variant))
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:
        list(pool.map(shard,tasks))


def dev_select(rows):
    scores={}
    for variant in VARIANTS:
        s=Counter()
        for row in rows:
            if not row["runs"]:continue
            r=row["runs"][0];i=r["intervention"];a=i["alarm"]["first"]
            x=replay(r["telemetry"]["trace"],row["args"],variant,i["planned"])
            b=x["first"]
            s["false_immediate"]+=int(r["success"] and a is not None)
            s["false_confirm"]+=int(r["success"] and b is not None)
            event=r["telemetry"]["events"].get("jaw_collision")
            if event:
                t=event["step"]
                old=a is not None and a["step"]<t
                new=b is not None and b["step"]<t
                s["before_immediate"]+=int(old);s["before_confirm"]+=int(new)
                s["lost_before"]+=int(old and not new)
                s["timely"]+=int(new and t-b["step"]>=50)
                s["short_delayed"]+=int(old and 0<t-a["step"]<50 and (not new or b["step"]>a["step"]))
            s.update("resolution_"+e["resolution"] for e in x["events"])
        scores[variant]=dict(s)
    winner=min(VARIANTS,key=lambda x:(scores[x].get("lost_before",0),scores[x].get("false_confirm",0),
                     -scores[x].get("timely",0),scores[x].get("short_delayed",0),VARIANTS.index(x)))
    return dict(winner=winner,scores=scores)


def describe(rows):
    counts=Counter();cases={k:[] for k in ("rescued_strict","lost_strict","new_collision","new_high","new_release_failure","safe_loss","safe_gain","short_lead")}
    for row in rows:
        if not row["runs"]: counts["reject"]+=1;continue
        runs=dict(zip(row["modes"],row["runs"]))
        for mode,r in runs.items():
            abort=r["intervention"]["abort"] is not None
            for key,val in (("strict",r["success"]),("collision",r["collision"]),("high",r["peak"]>2),
                            ("release_failure",not r["released"]),("abort",abort),("safe_abort",abort and v.safe(r))):
                counts[mode+"_"+key]+=int(val)
        if not all(m in runs for m in MODES):continue
        a,b,d=(runs[m] for m in MODES)
        event=a["telemetry"]["events"].get("jaw_collision")
        alarm=b["intervention"]["alarm"]["first"]
        new=d["intervention"]["alarm"]["first"]
        conditions=dict(rescued_strict=d["success"] and not b["success"],lost_strict=b["success"] and not d["success"],
             new_collision=d["collision"] and not b["collision"],new_high=d["peak"]>2>=b["peak"],
             new_release_failure=b["released"] and not d["released"],
             safe_loss=v.safe(b) and not v.safe(d) and d["intervention"]["abort"] is not None,
             safe_gain=v.safe(d) and not v.safe(b) and d["intervention"]["abort"] is not None,
             short_lead=bool(event and alarm and 0<event["step"]-alarm["step"]<50))
        for k,val in conditions.items():
            counts[k]+=int(val)
            if val:cases[k].append(row["args"][1:])
        counts["strict_false_immediate"]+=int(a["success"] and b["intervention"]["abort"] is not None)
        counts["strict_false_confirm"]+=int(a["success"] and d["intervention"]["abort"] is not None)
        counts["short_lead_delayed"]+=int(conditions["short_lead"] and (new is None or new["step"]>alarm["step"]))
        counts.update("resolution_"+e["resolution"] for e in d["intervention"]["alarm"]["events"])
    return dict(n=len(rows),counts=dict(counts),cases=cases)


def summarize(rows):
    return dict(all=describe(rows),by_shape_mass={f"{s}_{m}":describe([r for r in rows if r["args"][1]==s and r["args"][-1]==m])
             for s in c.ARMS for m in MASSES},actual=sum(len(r["runs"]) for r in rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SIZES,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--variant",choices=VARIANTS,default=VARIANTS[0])
    p.add_argument("--workers",type=int,default=4);p.add_argument("--read",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not a.read:collect(a.split,a.out,tuple(a.modes),a.variant,a.workers)
    rows=load(a.read or a.out,a.split)
    f.live.m.write(a.out/"summary.json",summarize(rows))
    if a.split=="dev" and a.modes==["base"]:
        f.live.m.write(a.out/"selection.json",dev_select(rows))


if __name__=="__main__":main()
