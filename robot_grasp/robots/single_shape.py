"""End-to-end transfer from boxes to true upright cylinders."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import multiframe as m

p = m.p
DIMS = {"dev": ((30,30,26),(43,43,46)),
        "holdout": ((28,28,24),(34,34,31),(40,40,38),(46,46,47),(52,52,56))}
SEEDS = {"dev":range(6111000,6111004),"holdout":range(6110100,6110112)}
PHYSICS = {"60g_mu1.6":(.06,1.6),"90g_mu1.0":(.09,1.),"110g_mu1.0":(.11,1.)}
SHAPES = ("box","cylinder")
DIGEST = "18cd1085252b0202bc56473e661b6f73557c1b439ba9e58586ccd4504f34de77"


def frozen():
    raw = (m.ROOT/"calibration/model.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("unexpected multiframe model")
    return json.loads(raw)


def block(job):
    shape,args = job
    m.d.b.collect_block(args,DIMS,SEEDS,m.d.Trial,m.MODES,physics=PHYSICS,shape=shape)


def collect(split,out,workers):
    for shape in SHAPES:
        (out/shape).mkdir(parents=True,exist_ok=True)
    jobs = [(shape,(split,i,j,out/shape)) for i in range(len(DIMS[split]))
            for j in range(0,len(SEEDS[split]),2) for shape in SHAPES]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def validate(rows,split,shape):
    if any(r["input"].get("shape","box")!=shape for r in rows):
        raise ValueError("unexpected shape")
    m.validate(rows,split,dims=DIMS,seeds=SEEDS,physics=PHYSICS,shape=shape)


def shape_summary(rows,split,shape,models):
    validate(rows,split,shape)
    cases = list(m.cases(rows,PHYSICS))
    report = m.summarize(cases,models,PHYSICS)
    report["oracle"] = sum(any(v["strict"] for v in r["actions"]) for r in cases)
    return report,cases


def match(left,right,split,models):
    def index(cases):
        return {(r["seed"],r["identity"],r["physics"]):r for r in cases}
    a,z = index(left),index(right)
    if a.keys()!=z.keys() or len(a)!=len(left) or len(z)!=len(right):
        raise ValueError("unpaired shape records")
    counts = {s:[0,0,0] for s in SEEDS[split]}
    for key,x in a.items():
        outcomes = []
        for case in (x,z[key]):
            actions = np.asarray([v["strict"] for v in case["actions"]])
            outcomes.append(actions[m.policies(case,models)["combined"]])
        u,v = outcomes
        c = counts[key[0]]
        c[0] += int(np.sum(~u & v))
        c[1] += int(np.sum(u & ~v))
        c[2] += len(u)
    totals = np.array(list(counts.values()))
    win,loss,n = totals.sum(axis=0).tolist()
    delta = (totals[:,0]-totals[:,1])/totals[:,2]
    indices = np.random.default_rng(6111).integers(len(delta),size=(10000,len(delta)))
    return dict(draws=n,recovered=win,regressed=loss,delta=(win-loss)/n,
                interval=np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist())


def summarize(folder,split):
    models = frozen()
    reports,cases = {},{}
    for shape in SHAPES:
        reports[shape],cases[shape] = shape_summary(p.cal.load(folder/shape),split,shape,models)
    return dict(model_sha256=DIGEST,shapes=reports,
                cylinder_minus_box=match(cases["box"],cases["cylinder"],split,models))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=DIMS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--collect",action="store_true")
    group.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    args = parser.parse_args()
    frozen()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.collect:
        collect(args.split,args.out,args.workers)
    m.write(args.out/"summary.json",summarize(args.read or args.out,args.split))


if __name__=="__main__":
    main()
