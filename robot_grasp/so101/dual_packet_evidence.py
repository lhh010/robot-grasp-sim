"""Causal first-two-packet screening on fresh stock placement trajectories."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import normal_release_motion as n
from robot_grasp.so101 import preload_touch as touch
from robot_grasp.so101 import sustained

g,c,f,l=n.g,n.c,n.f,n.l
SIZES={"dev":((37,38),(46,47),(52,51),(56,57)),
       "holdout":((35,36),(43,42),(48,47),(54,53),(58,59))}
SEEDS={"dev":range(8451000,8451006),"holdout":range(8450100,8450124)}
MASSES=(135,145)
STRIDE=c.STRIDE
DELAY=20
SHORT=60
SHARD=4
ROOT=Path("experiments/dual_packet_evidence")
# The threshold family is fixed before dev. Ordering is the tie-break, baseline first.
MIN_THRESH=(.25,.5,1.,1.5)
RATIO_THRESH=(.025,.05,.1,.2)
GAP_THRESH=(.5,0.,-.5)
RULES={"baseline":("baseline",None,None)}
for kind,thresholds in (("min",MIN_THRESH),("ratio",RATIO_THRESH),("gap",GAP_THRESH)):
    for t in thresholds:
        RULES[f"{kind}_{t:g}"]=(kind,t,None)
for kind,thresholds in (("min",MIN_THRESH),("ratio",RATIO_THRESH)):
    for t in thresholds:
        for d in GAP_THRESH:
            RULES[f"{kind}_{t:g}_or_gap_{d:g}"]=(kind,t,d)
FIXED="min_0.5_or_gap_0"


def first_pair(trace,keep,noise,gap,end):
    """Read only past packets, stop at the first baseline-positive scheduled pair."""
    prev=None
    before="start"
    predecessor=None
    for j,x in enumerate(trace):
        source=x[0]
        if source+DELAY>end:
            break
        if x[1]!="place" or not keep[j]:
            prev=None
            before="other_phase" if x[1]!="place" else "missing"
            continue
        load=np.maximum(0.,np.asarray(x[2:4])+noise[j])
        if float(max(load))<=2:
            prev=None;before="low";continue
        packet=dict(source=int(source),arrival=int(source+DELAY),
                    force_N=load.tolist(),opening_mm=float(x[5]+gap[j]))
        if prev is not None and source-prev["source"]==STRIDE:
            return dict(first=prev,second=packet,usable=int(source+DELAY+1),predecessor=predecessor)
        prev=packet;predecessor=before;before="high"
    return None


def features(pair):
    x=pair["second"]["force_N"]
    return dict(min_N=min(x),ratio=min(x)/max(x),
                aperture_delta_mm=pair["second"]["opening_mm"]-pair["first"]["opening_mm"])


def accepts(pair,name):
    if pair is None:
        return False
    kind,t,d=RULES[name]
    if kind=="baseline":return True
    x=features(pair)
    if kind=="gap":return x["aperture_delta_mm"]<=t
    value=x["min_N" if kind=="min" else "ratio"]
    return bool(value>=t or (d is not None and x["aperture_delta_mm"]<=d))


def jobs(split):
    return [(split,shape,w,h,seed,mass) for shape in c.ARMS for w,h in SIZES[split]
            for seed in SEEDS[split] for mass in MASSES]


def simulate(args):
    # Unmodified original stock lane from normal_release_motion.simulate.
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
    info=dict(args=list(args),model=f.s.DIGEST,rule=g.RULE,runs=[])
    if reason!="complete" or plan["frame"]!=0:
        return dict(info,status="clean_observation_reject",path=None,depth=f.a.sha(frames[old["frame"]]),
                    observation_reject=dict(reason=reason,frame=old["frame"]))
    obs.update(candidate=plan["candidate"],observation=f.vision.propose(plan["image"]),depth_sha256=f.a.sha(plan["image"]))
    trial=g.Trial("so101",item)
    trial.models=f.s.frozen();trial.args=tuple(args[1:]);trial.scene_args=args;trial.rule=g.RULE;trial.loss_channel="mixed"
    result=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=("withdraw",))
    runs=result["values"].get(key,[])
    for r in runs:
        first=(r["first"] or {}).get("step")
        checkpoints=sorted({l.N}|({first} if first else set()))
        r["prefixes"]={str(k):r["prefixes"][k-1] for k in checkpoints}
    return dict(info,status=result["status"],path=result.get("path_hash"),depth=obs["depth_sha256"],runs=runs)


def case(row):
    args=row["args"]
    if not row["runs"]:
        return dict(args=args,group="reject",pair=None,lead_ms=None,actual=0)
    r=row["runs"][0]
    if r["stop"]:
        return dict(args=args,group="early",pair=None,lead_ms=None,actual=1)
    trace=r["telemetry"]["trace"]
    if [x[0] for x in trace]!=list(range(1,r["steps"]+1,STRIDE)):
        raise ValueError("missing source index")
    keep,noise,gap=n.v.channel(args)
    alarm=r["intervention"]["abort"]
    deadline=r["intervention"]["planned"]["place"]
    end=min(deadline,alarm["step"]-1) if alarm else deadline
    pair=first_pair(trace,keep,noise,gap,end)
    old=touch.first_high(trace,keep,noise,end)
    actual=None if pair is None else dict(sources=[pair["first"]["source"],pair["second"]["source"]],usable=pair["usable"])
    if actual!=old or (actual or {}).get("usable")!=sustained.detect(trace,keep,noise,end,2):
        raise ValueError("baseline parity")
    if pair is not None:
        assert pair["second"]["arrival"]<=end and pair["usable"]==pair["second"]["arrival"]+1
        assert pair["second"]["source"]-pair["first"]["source"]==STRIDE
        assert all(max(pair[k]["force_N"])>2 for k in ("first","second"))
    group="alarm" if alarm else "released" if r["released"] else "failed"
    return dict(args=args,group=group,pair=pair,features=features(pair) if pair else None,
                lead_ms=2*(deadline+1-pair["usable"]) if pair else None,actual=1,
                strict=r["success"],collision=r["collision"],high=r["peak"]>2)


def verify(row):
    if row["model"]!=f.s.DIGEST or row["rule"]!=g.RULE:
        raise ValueError("unexpected model")
    rs=row["runs"]
    if row["status"]!="admitted":
        assert not rs
    else:
        assert len(rs)==1 and row["path"]
        r=rs[0]
        assert r["mass"]==row["args"][-1]/1000 and bool(r["contacts_bad"])==r["collision"]
        alarm=r["intervention"]["alarm"].copy()
        if alarm["first"]:alarm["first"]={k:v for k,v in alarm["first"].items() if k!="prefix"}
        assert n.v.replay(r["telemetry"],row["args"],g.RULE,r["intervention"]["planned"])==alarm
    return case(row)


def shard(task):
    split,shape,i,j,out=task
    w,h=SIZES[split][i]
    rows=[simulate((split,shape,w,h,seed,mass)) for seed in SEEDS[split][j:j+SHARD] for mass in MASSES]
    for row in rows:verify(row)
    p=out/shape/f"{i}-{j:02}.json.xz";tmp=p.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(c.canonical(rows),preset=4));tmp.replace(p)
    print(split,shape,i,j,"complete",flush=True)


def load(out,split):
    rows=[r for shape in c.ARMS for p in sorted((out/shape).glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    ks=[tuple(r["args"]) for r in rows]
    if len(ks)!=len(set(ks)) or set(ks)!=set(jobs(split)):
        raise ValueError("incomplete or duplicated cohort")
    return [verify(r) for r in rows]


def collect(split,out,workers):
    tasks=[]
    for shape in c.ARMS:
        (out/shape).mkdir(parents=True,exist_ok=True)
        for i in range(len(SIZES[split])):
            for j in range(0,len(SEEDS[split]),SHARD):
                p=out/shape/f"{i}-{j:02}.json.xz"
                if not p.exists():tasks.append((split,shape,i,j,out))
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:list(pool.map(shard,tasks))


def stratum(x):
    return x["args"][1]=="cylinder" and x["args"][-1]==145


def stats(items,rule):
    vals=[x["lead_ms"] for x in items if accepts(x["pair"],rule)]
    return dict(n=len(items),hits=len(vals),miss=len(items)-len(vals),
                short=sum(t<SHORT for t in vals),min_ms=min(vals,default=None),
                median_ms=float(np.median(vals)) if vals else None,max_ms=max(vals,default=None))


def groups(cases,rule):
    return {k:stats([x for x in cases if x["group"]==k],rule)
            for k in ("failed","released","alarm","reject","early")}


def selection(cases):
    base=groups(cases,"baseline")
    subgroup=[x for x in cases if stratum(x)]
    challenge=all(any(x["group"]==k and x["pair"] is not None for x in subgroup)
                  for k in ("failed","released"))
    table={}
    for name in RULES:
        z=groups(cases,name)
        table[name]=dict(failed_hits=z["failed"]["hits"],released_hits=z["released"]["hits"],
                        failed_short=z["failed"]["short"],alarm_hits=z["alarm"]["hits"],
                        eligible=(z["failed"]["hits"]==base["failed"]["hits"] and
                                  z["failed"]["short"]==base["failed"]["short"] and
                                  z["alarm"]["hits"]<=base["alarm"]["hits"]))
    name=min((k for k,z in table.items() if z["eligible"]),
             key=lambda k:(table[k]["released_hits"],list(RULES).index(k))) if challenge else "baseline"
    return dict(selected=name,challenge_covered=challenge,table=table,
                family={k:list(v) for k,v in RULES.items()},fixed=FIXED)


def paired(cases,rule,seeds):
    rng=np.random.default_rng(84528)
    ix=rng.integers(len(seeds),size=(10000,len(seeds)))
    out={}
    for group in ("released","failed","alarm"):
        removed=np.array([sum(x["group"]==group and x["args"][4]==seed and
                      accepts(x["pair"],"baseline") and not accepts(x["pair"],rule) for x in cases)
                      for seed in seeds])
        out[group]=dict(removed=int(removed.sum()),by_seed=removed.tolist(),
                        interval95=np.quantile(removed[ix].sum(1),[.025,.975]).tolist())
    return out


def summarize(cases,rule,seeds):
    names=list(dict.fromkeys(("baseline",rule,FIXED)))
    groups_by={}
    for title,subset in (("all",cases),("cylinder_145",[x for x in cases if stratum(x)]),
                         ("other",[x for x in cases if not stratum(x)])):
        groups_by[title]={key:dict(groups=groups(subset,key),paired=paired(subset,key,seeds)) for key in names}
    return dict(n=len(cases),actual=sum(x["actual"] for x in cases),selected=rule,fixed=FIXED,
                seeds=list(seeds),groups=groups_by,cases=[dict(x,decisions={key:accepts(x["pair"],key) for key in names}) for x in cases])


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def freeze(out,path,chosen):
    files=[Path(__file__).resolve().relative_to(Path.cwd().resolve()),ROOT/"PROTOCOL.md",out/"summary.json",
           out/"selection.json",*sorted(out.glob("*/*.xz"))]
    result=dict(selected=chosen,sha256={str(p):sha(p) for p in files})
    path.write_text(json.dumps(result,indent=2)+"\n")


def load_frozen(path):
    z=json.loads(path.read_text())
    assert z["selected"] in RULES
    for p,h in z["sha256"].items():
        if sha(p)!=h:raise ValueError("freeze hash mismatch: "+p)
    return z["selected"]


def historical(rule,parent=Path("experiments")):
    """Separate immutable historical audit; never used for selection."""
    p=parent/"place_preload"
    s=parent/"sustained"
    from robot_grasp.so101 import place_preload
    out={}
    for split in ("dev","holdout"):
        rows=place_preload.load(p/split,split)
        a=[case(x) for x in rows]
        old=json.loads((p/(split+"_touch.json")).read_text())
        old_by={tuple(x["args"]):x for x in old["cases"]}
        for x in a:
            if x["group"] in ("reject","early"):continue
            y=old_by[tuple(x["args"])]
            assert (x["group"],x["lead_ms"])==(y["group"],y["lead_ms"])
        out["alpha26_"+split]=summarize(a,rule,list(place_preload.SEEDS[split]))
        b=[]
        old=json.loads((s/split/"summary.json").read_text())
        for i,args in enumerate(sustained.jobs(split)):
            row=json.loads(lzma.decompress((s/split/f"{i:03}.xz").read_bytes()))
            n.verify(row);x=case(row);y=old["cases"][i]
            assert tuple(x["args"])==args and x["group"]==y["group"] and x["lead_ms"]==y.get("2")
            b.append(x)
        out["alpha27_"+split]=summarize(b,rule,list(sustained.SEEDS[split]))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=(*SIZES,"historical"),required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path);p.add_argument("--frozen",type=Path);p.add_argument("--freeze",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.split=="historical":
        if not a.frozen:p.error("frozen rule required")
        f.live.m.write(a.out/"historical.json",historical(load_frozen(a.frozen)));return
    if a.split=="holdout" and not a.frozen:p.error("frozen rule required before holdout")
    rule=load_frozen(a.frozen) if a.frozen else None
    if not a.read:collect(a.split,a.out,a.workers)
    cases=load(a.read or a.out,a.split)
    if a.split=="dev":
        picked=selection(cases)
        f.live.m.write(a.out/"selection.json",picked);rule=picked["selected"]
    f.live.m.write(a.out/"summary.json",summarize(cases,rule,list(SEEDS[a.split])))
    if a.freeze:
        if a.split!="dev" or a.read:p.error("freeze newly collected dev only")
        freeze(a.out,a.freeze,rule)


if __name__=="__main__":main()
