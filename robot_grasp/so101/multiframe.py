"""Independent training, calibration and evaluation of causal late grip decisions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from robot_grasp.robots.early_grasp_risk import logistic, write
from robot_grasp.so101 import boost_deadline as d

p = d.p
DIMS = {"train": ((51,24,19),(56,29,21),(62,32,23),(68,36,26)),
        "calibration": ((53,25,19),(59,28,22),(64,34,24),(70,38,27)),
        "holdout": ((54,24,20),(57,27,21),(61,30,22),(66,35,25),(71,39,29))}
SEEDS = {"train":range(6101000,6101004),"calibration":range(6102000,6102004),
         "holdout":range(6100100,6100112)}
PHYSICS = {f"{g}g_mu{u}":(g/1000,u) for g,u in
           ((50,1.6),(68,1.),(82,1.2),(93,1.),(105,1.4),(116,1.))}
MODES = ("low","boost100","boost180")
MODELS = ("shear","combined")
GATES = (.001,.005,.01,.025,.05,.1,.2,.4)
ROOT = Path("experiments/so101_multiframe")


def block(job):
    d.b.collect_block(job,DIMS,SEEDS,d.Trial,MODES,physics=PHYSICS)


def collect(split,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(split,i,j,out) for i in range(len(DIMS[split])) for j in range(0,len(SEEDS[split]),2)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def groups(rows,physics=PHYSICS):
    for row in rows:
        for key in physics:
            yield row["input"],key,row["arms"]["so101"]["values"].get(key,[None]*3)


def validate(rows,split,*,dims=DIMS,seeds=SEEDS,physics=PHYSICS,shape="box"):
    expected = {(f"{split}_{i}",s):size for i,size in enumerate(dims[split]) for s in seeds[split]}
    p.validate_pairs(rows,expected,arms=("so101",),physics=physics,grips=(.60,)*3,shape=shape)
    for _,_,runs in groups(rows,physics):
        ref = runs[0]
        if not ref:
            continue
        for mode,r,t in zip(MODES,runs,(None,50,90)):
            if (r["mode"],r["switch"],r["high_steps"])!=(mode,t,1900-t if t else 0):
                raise ValueError("unexpected boost schedule")
            if r["decision"] or r["windows"]!=ref["windows"] or [s["step"] for s in r["samples"]]!=list(range(10,91,10)):
                raise ValueError("invalid tactile record")
            for j in d.DEADLINES:
                if not t or j<=t:
                    if (not r["prefixes"][str(j)] or r["prefixes"][str(j)]!=ref["prefixes"][str(j)]
                            or r["samples"][:j//10]!=ref["samples"][:j//10]):
                        raise ValueError("inconsistent branch prefix")
            loads = [r["normal_Ns"],r["drive_Ns"],*r["stage_normal_Ns"].values()]
            if min(loads)<0 or not np.isfinite(loads).all() or abs(sum(loads[2:])-loads[0])>1e-8:
                raise ValueError("invalid load integral")


def stats(x):
    if len(x)==0:
        return [0.]*8
    return [np.mean(x),np.std(x),min(x),max(x),np.median(x),x[0],x[-1],x[-1]-x[0]]


def inputs(shear,normal):
    mask = [v is not None for v in shear]
    if len(mask)!=7 or len(normal)!=7:
        raise ValueError("expected seven packet slots")
    valid = [v for v in shear if v is not None]
    side = np.asarray(normal,dtype=float)[mask]
    return np.asarray(mask+stats(valid)+stats(side.min(axis=1))+stats(abs(side[:,0]-side[:,1])),float)


def draws(obs,samples):
    rng = d.channel_rng(obs)
    nrng = np.random.default_rng([6102,obs["seed"],int(obs["identity"].split("_")[-1])])
    source = [s["shear_N"] for s in samples[:7]]
    normals = np.array([s["normal_N"] for s in samples[:7]])
    for _ in range(d.DRAWS):
        ch = d.realization(rng)
        packets = d.received(source,ch,90)
        normal = np.maximum(0.,normals+nrng.normal(0,.03,2)+nrng.normal(0,.05,(7,2)))
        early = d.wants_high(packets[:3])
        enough = sum(v is not None for v in packets)>=3
        yield (early,enough,d.wants_high(packets,3),
               max((v for v in packets if v is not None),default=0.)>.735,inputs(packets,normal))


def cases(rows,physics=PHYSICS):
    for obs,key,g in groups(rows,physics):
        actions = list(map(d.metrics,g))
        if g[0]:
            early,enough,old,peak,x = map(np.asarray,zip(*draws(obs,g[0]["samples"])))
        else:
            early = enough = old = peak = np.ones(d.DRAWS,bool)
            x = np.zeros((d.DRAWS,31))
        yield dict(seed=obs["seed"],identity=obs["identity"],physics=key,actions=actions,
                   early=early,eligible=~early & enough,old=old,peak=peak,x=x)


def variants(x,name):
    return x[:,:15] if name=="shear" else x


def train(records):
    matrix = np.concatenate([r["x"][r["eligible"]] for r in records])
    y = np.concatenate([np.full(int(r["eligible"].sum()),
                        not d.admissible(d.regression(r["actions"],0)),float) for r in records])
    if not 0<y.sum()<len(y):
        raise ValueError("training requires both outcomes")
    result = {}
    for name in MODELS:
        x = variants(matrix,name)
        center,scale = x.mean(0),np.maximum(x.std(0),1e-4)
        design = np.column_stack((np.ones(len(x)),(x-center)/scale))
        w = np.zeros(design.shape[1])
        for _ in range(1000):
            grad = design.T@(logistic(design@w)-y)/len(y)
            grad[1:] += .01*w[1:]
            w -= .1*grad
        result[name] = dict(n=len(y),unsafe=int(y.sum()),center=center.tolist(),
                            scale=scale.tolist(),weights=w.tolist())
    return result


def risk(r,name,model):
    w = np.array(model["weights"])
    x = (variants(r["x"],name)-model["center"])/model["scale"]
    return logistic(w[0]+x@w[1:])


def choose(r,prob,gate):
    if gate is None:
        return np.ones(d.DRAWS,int)
    return np.where(r["early"],1,np.where(r["eligible"] & (prob<gate),0,2))


def policies(r,models):
    fixed = {mode:np.full(d.DRAWS,i) for i,mode in enumerate(MODES)}
    fixed["sequential"] = np.where(r["early"],1,np.where(r["old"],2,0))
    fixed["conservative"] = np.where(r["early"],1,np.where(r["eligible"] & ~r["peak"],0,2))
    for name in MODELS:
        fixed[name] = choose(r,risk(r,name,models[name]),models[name]["gate"])
    return fixed


def paired(actions,choices,baseline):
    metrics = ("strict","clean",*d.HAZARDS)
    result = {}
    for field in metrics:
        values = np.array([a[field] for a in actions],bool)
        a,z = values[baseline],values[choices]
        result[field+"_removed"] = int(np.sum(a & ~z))
        result[field+"_new"] = int(np.sum(~a & z))
    return result


def calibrate(records,models):
    result = {}
    for name in MODELS:
        probs = [risk(r,name,models[name]) for r in records]
        trials = []
        for gate in (None,*GATES):
            totals = {}
            loads = []
            for r,q in zip(records,probs):
                a = r["actions"]
                choice = choose(r,q,gate)
                loads.append(np.mean(np.array([v["normal_Ns"] for v in a])[choice]))
                for k,v in paired(a,choice,1).items():
                    totals[k] = totals.get(k,0)+v
            trials.append(dict(gate=gate,normal_Ns=float(np.mean(loads)),passed=d.admissible(totals),**totals))
        winner = min((t for t in trials if t["passed"]),key=lambda t:t["normal_Ns"])
        result[name] = dict(**models[name],gate=winner["gate"],calibration=trials)
    return result


def score(r,models):
    picks = policies(r,models)
    actions = r["actions"]
    row = {k:r[k] for k in ("identity","seed","physics","actions")}
    row["results"] = {}
    for name,choice in picks.items():
        counts = np.bincount(choice,minlength=3)
        means = {k:float(np.dot(counts,[a[k] for a in actions])/d.DRAWS) for k in actions[0]}
        row["results"][name] = dict(counts=counts.tolist(),means=means,
            vs_high=paired(actions,choice,1),vs_sequential=paired(actions,choice,picks["sequential"]))
    return row


def describe(rows):
    report = {}
    for name in rows[0]["results"]:
        group = [r["results"][name] for r in rows]
        means = {k:float(np.mean([v["means"][k] for v in group])) for k in group[0]["means"]}
        pairs = {f:{k:sum(v[f][k] for v in group) for k in group[0][f]}
                 for f in ("vs_high","vs_sequential")}
        report[name] = dict(means=means,counts=np.sum([v["counts"] for v in group],axis=0).tolist(),
                            passes_risk_check=d.admissible(pairs["vs_high"]),**pairs)
    return report


def summarize(records,models,physics=PHYSICS):
    rows = [score(r,models) for r in records]
    seeds = sorted({r["seed"] for r in rows})
    deltas = np.array([np.mean([r["results"]["combined"]["means"]["normal_Ns"]-
                               r["actions"][1]["normal_Ns"] for r in rows if r["seed"]==s]) for s in seeds])
    ids = np.random.default_rng(6101).integers(len(seeds),size=(10000,len(seeds)))
    return dict(n=len(rows),draws=d.DRAWS,all=describe(rows),
                by_physics={k:describe([r for r in rows if r["physics"]==k]) for k in physics},
                combined_load_delta=float(deltas.mean()),
                interval=np.quantile(deltas[ids].mean(1),[.025,.975]).tolist(),records=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",required=True,choices=DIMS)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--model",type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--read",type=Path)
    group.add_argument("--collect",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    split = args.split
    if split!="train":
        previous = "train" if split=="calibration" else "calibration"
        raw = (args.model or ROOT/previous/"model.json").read_bytes()
        models = json.loads(raw)
        if split=="holdout" and any("gate" not in models[m] for m in MODELS):
            parser.error("calibrated model required")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.collect:
        collect(split,args.out,args.workers)
    rows = p.cal.load(args.read or args.out)
    validate(rows,split)
    records = list(cases(rows))
    if split=="train":
        write(args.out/"model.json",train(records))
        return
    if split=="calibration":
        models = calibrate(records,models)
        write(args.out/"model.json",models)
    report = summarize(records,models)
    report["input_model_sha256"] = hashlib.sha256(raw).hexdigest()
    write(args.out/"summary.json",report)


if __name__=="__main__":
    main()
