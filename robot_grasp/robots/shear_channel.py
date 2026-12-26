"""Causal grip selection through a noisy and delayed tactile channel."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots import shear_boost as b
from robot_grasp.robots.early_grasp_risk import logistic, predict, write
from robot_grasp.robots.heavy_lift import run_cli

p = b.p
DIMS = {"dev": ((52,24,19),(61,33,22)),
        "holdout": ((51,25,19),(57,28,20),(60,31,21),(67,37,25),(64,35,24))}
SEEDS = {"dev": range(6041000,6041004), "holdout": range(6040100,6040112)}
MODES = (*b.MODES,"noisy","fallback","learned")
ROOT = Path("experiments/shear_channel")


def receive(early,rng):
    if len(early)!=3:
        raise ValueError("only the three packets due by 100 ms")
    signal = np.asarray(early)+rng.normal(0,.08)+rng.normal(0,.12,3)
    keep = rng.random(3)>=.25
    return [float(max(0.,v)) if k else None for v,k in zip(signal,keep)]


def features(packets):
    valid = [v for v in packets if v is not None]
    if not valid:
        return np.zeros(4)
    return np.array([len(valid)/3,np.mean(valid),np.median(valid),np.std(valid)])


def train():
    rows = p.cal.load(Path("experiments/shear_boost/dev"))
    b.validate(rows,"dev")
    rng = np.random.default_rng(6040)
    x,y = [],[]
    for row in rows:
        for key in p.PHYSICS:
            low,high,_ = row["arms"]["so101"]["values"][key]
            target = not low["result"]["success"] and high["result"]["success"]
            for _ in range(256):
                x.append(features(receive(low["shear_N"][:3],rng)))
                y.append(target)
    x,y = np.asarray(x),np.asarray(y,float)
    center,scale = x.mean(axis=0),np.maximum(x.std(axis=0),1e-4)
    design = np.column_stack((np.ones(len(x)),(x-center)/scale))
    w = np.zeros(design.shape[1])
    for _ in range(1000):
        grad = design.T@(logistic(design@w)-y)/len(y)
        grad[1:] += .01*w[1:]
        w -= .1*grad
    return dict(features=["available","mean","median","std"],n=len(y),positives=int(y.sum()),
                center=center.tolist(),scale=scale.tolist(),weights=w.tolist(),threshold=.10)


def decide(mode,packets,model):
    x = features(packets)
    if mode=="learned":
        return predict(model,x)>=model["threshold"]
    if mode not in ("noisy","fallback"):
        raise ValueError("unknown channel policy")
    return bool(x[2]>.735) if x[0] else mode=="fallback"


DIGEST = "5936ec8fe5a42fe7d556dd1a30c102793ad293f78591a6f8baf9611b4caf9c16"


def frozen(path=ROOT/"model.json"):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("unexpected channel model")
    return json.loads(raw)


def channel_rng(obs):
    return np.random.default_rng([obs["seed"],int(obs["identity"].split("_")[-1])])


class ChannelTrial(b.ShearTrial):
    def __init__(self,arm,item):
        super().__init__(arm,item)
        self.model = frozen()

    def measure_grip(self,obs,paths,mode):
        self.rng = channel_rng(obs)
        self.packets = None
        record = super().measure_grip(obs,paths,mode)
        record["packets"] = self.packets
        return record

    def should_boost(self):
        if self.mode in b.MODES:
            return super().should_boost()
        self.packets = receive(self.shear[:3],self.rng)
        return decide(self.mode,self.packets,self.model)


def block(job):
    b.collect_block(job,DIMS,SEEDS,ChannelTrial,MODES)


def collect(split,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(split,i,j,out) for i in range(len(DIMS[split])) for j in range(0,len(SEEDS[split]),2)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def validate(rows,split):
    model = frozen()
    expected = {(f"{split}_{i}",s):dims for i,dims in enumerate(DIMS[split]) for s in SEEDS[split]}
    p.validate_pairs(rows,expected,arms=("so101",),grips=(b.LOW,b.HIGH)+(b.LOW,)*4)
    for row in rows:
        for group in row["arms"]["so101"]["values"].values():
            low = group[0]
            if tuple(r["mode"] for r in group)!=MODES:
                raise ValueError("wrong policy order")
            packets = receive(low["shear_N"][:3],channel_rng(row["input"]))
            trajectories = {}
            for r in group:
                mode = r["mode"]
                if mode!="high" and (r["windows"]!=low["windows"] or r["shear_N"]!=low["shear_N"]):
                    raise ValueError("mismatched prefix")
                if mode not in b.MODES:
                    if (len(r["packets"])!=3 or any(
                        (u is None)!=(v is None) or (u is not None and abs(u-v)>1e-12)
                        for u,v in zip(packets,r["packets"]))):
                        raise ValueError("invalid delivery")
                    active = decide(mode,r["packets"],model)
                else:
                    active = mode=="high" or (mode=="shear" and b.boost(r["shear_N"]))
                steps = (2310 if mode=="high" else 1850) if active else 0
                if (r["high_steps"]!=steps or r["hold_steps"]!=2310 or
                        r["end_grip"]!=(b.HIGH if active else b.LOW)):
                    raise ValueError("wrong grip schedule")
                if trajectories.setdefault(steps,r["result"])!=r["result"]:
                    raise ValueError("inconsistent trajectory")


def describe(groups):
    if not groups:
        return dict(n=0)
    out = b.describe(groups,MODES)
    for i,mode in enumerate(MODES[:-1]):
        baseline = [bool(g[i] and g[i]["high_steps"]) for g in groups]
        learned = [bool(g[-1] and g[-1]["high_steps"]) for g in groups]
        out["paired"][mode]["high_count"] = dict(
            new=sum(y and not x for x,y in zip(baseline,learned)),
            removed=sum(x and not y for x,y in zip(baseline,learned)))
    return out


def paired_intervals(rows,split):
    blocks = []
    for seed in SEEDS[split]:
        cases = [r["arms"]["so101"]["values"].get(k,[None]*len(MODES))
                 for r in rows if r["input"]["seed"]==seed for k in p.PHYSICS]
        rate = np.mean([[p.flags(r)["strict"] for r in case] for case in cases],axis=0)
        blocks.append(rate[-1]-rate[:-1])
    n = len(blocks)
    indices = np.random.default_rng(6041).integers(n,size=(10000,n))
    means = np.array(blocks)[indices].mean(axis=1)
    limits = np.quantile(means,[.025,.975],axis=0).T
    return dict(zip(MODES[:-1],limits.tolist()))


def summarize(rows,split):
    validate(rows,split)
    groups = {k:[r["arms"]["so101"]["values"].get(k,[None]*len(MODES)) for r in rows] for k in p.PHYSICS}
    all_groups = [g for values in groups.values() for g in values]
    availability = {str(n):describe([g for g in all_groups if g[3] and
                    sum(v is not None for v in g[3]["packets"])==n]) for n in range(4)}
    return dict(model_sha256=DIGEST,all=describe(all_groups),available=availability,
                learned_minus_baseline=paired_intervals(rows,split),
                by_physics={k:describe(v) for k,v in groups.items()})


if __name__=="__main__":
    run_cli(__doc__,DIMS,collect,summarize)
