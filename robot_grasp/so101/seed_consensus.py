"""Sensitivity of a frozen pre-lift selector to removal of training seed blocks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import arrival_window as a

p = a.p
ROOT = Path("experiments/seed_consensus")
LANES = ("arrival40","arrival100")
POLICIES = ("stock","early","full","consensus")


def jobs():
    return [("holdout",shape,w,h,k,m) for shape in p.t.d.c.ARMS
            for w,h in ((37,38),(44,45),(51,53),(57,58)) for k in range(8960100,8960106)
            for m in p.t.d.MASSES]


def train(model):
    data=[]
    for split in p.t.SIZES:
        root=Path("experiments/grip_transfer")/split
        for i,args in enumerate(p.t.jobs(split)):
            r=p.record(root/f"{i:03}.xz",args)
            if r["paired"] and r["x"] is not None:
                data.append(r)
    x=np.array([r["x"] for r in data])
    if len(x)!=model["usable"] or not np.allclose(x.mean(0),model["mean"],atol=1e-10,rtol=0):
        raise ValueError("training data changed")
    x=(x-model["mean"])/model["std"]
    seeds=np.array([r["args"][4] for r in data])
    variants=[]
    for seed in np.unique(seeds):
        keep=seeds!=seed
        weights={}
        for mode in p.MODES:
            weights[mode]={}
            for target in p.TARGETS:
                y=np.array([r[mode][target] for r in data],float)
                weights[mode][target]=dict(coef=p.fit(x[keep],y[keep]))
        variants.append(dict(model,weights=weights,excluded=int(seed),usable=int(keep.sum())))
    if len(variants)!=14:
        raise ValueError("wrong number of seed blocks")
    return variants


def choice(features,base,variants):
    if not variants:
        raise ValueError("missing ensemble")
    votes=sum(p.predict(features,v)[0]=="early" for v in variants)
    return dict(votes=votes,full=base,consensus="early" if base=="early" and votes==len(variants) else "stock")


def evaluate(path,args,base,variants):
    x=a.evaluate(path,args,base)
    if not x["paired"]:
        return x
    windows=x.pop("windows")
    x["decisions"]={k:choice(windows[k]["features"],windows[k]["mode"],variants) for k in LANES}
    return x


def report(rows,lane):
    seeds=sorted({x["args"][4] for x in rows})
    ix=np.random.default_rng(896).integers(len(seeds),size=(10000,len(seeds)))
    stats={}
    for policy in POLICIES:
        chosen=[x["decisions"][lane].get(policy,policy) for x in rows]
        outcomes=[x[m] for x,m in zip(rows,chosen)]
        r=stats[policy]=dict(early=chosen.count("early"),peak=max(z["peak"] for z in outcomes))
        for g in p.TARGETS:
            r[g]=sum(z[g] for z in outcomes)
            sign=1 if g=="success" else -1
            r[g+"_worse"]=[x["args"] for x,z in zip(rows,outcomes)
                           if sign*(int(z[g])-int(x["stock"][g]))<0]
            if policy=="consensus":
                diff=np.array([sum(int(z[g])-int(x[x["decisions"][lane]["full"]][g])
                                   for x,z in zip(rows,outcomes) if x["args"][4]==k) for k in seeds])
                r[g+"_delta95"]=np.quantile(diff[ix].sum(1),[.025,.975]).tolist()
    return stats


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=("train","history","holdout"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--read",type=Path)
    parser.add_argument("--ensemble",type=Path,default=ROOT/"train/models.json")
    parser.add_argument("--workers",type=int,default=4)
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    write=p.t.d.f.live.m.write
    base=json.loads((p.ROOT/"train/model.json").read_bytes())
    if opt.split=="train":
        write(opt.out/"models.json",train(base))
    else:
        variants=json.loads(opt.ensemble.read_bytes())
        if len({v["excluded"] for v in variants})!=14 or len(variants)!=14:
            raise ValueError("expected 14 distinct exclusions")
        history=opt.split=="history"
        source=Path("experiments/arrival_window/holdout") if history else opt.read or opt.out
        expected=a.jobs() if history else jobs()
        tasks=[(source/f"{i:03}.xz",args) for i,args in enumerate(expected)]
        if not history and not opt.read:
            with ProcessPoolExecutor(opt.workers) as pool:
                list(pool.map(p.t.collect,tasks))
        cases=[evaluate(path,args,base,variants) for path,args in tasks]
        rows=[x for x in cases if x["paired"]]
        write(opt.out/"summary.json",dict(cases=cases,paired=len(rows),
                                         reports={k:report(rows,k) for k in LANES}))
