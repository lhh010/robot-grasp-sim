"""Offline CART veto using only timestamped table and jaw readings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import pad_attachment as sim

base = sim.lift_bench
ROOT = Path("experiments/unload_risk")
SEEDS = {"dev":range(10901000,10901004),"holdout":range(10902000,10902012)}
ITEMS = {"dev":[(36,36,42,2),(40,38,44,6)],
         "holdout":[(34,34,40,2),(36,38,41,3),(38,40,42,4),(40,36,43,5),(42,40,44,6)]}
STREAMS = ("normal","empty","noise","empty_noise","empty_noise_slow")


def jobs(split):
    return [(s,*dims,p,k) for s in SEEDS[split] for dims in ITEMS[split]
            for p in base.PADS for k in sim.LIMITS if p or k=="free"]


def observe(job,z,key):
    if key not in STREAMS:
        raise ValueError(key)
    signal = z[:,:3].copy()
    if "empty" in key:
        signal = sim.false_empty(signal)
    signal = signal[90:750].copy()
    if "noise" in key:
        rng = np.random.default_rng([109,*job[:5]])
        signal += rng.normal(size=signal.shape)*[.0005*9.81,.01,.01]
    if "slow" in key:
        signal = np.repeat(signal[::10],10,axis=0)
    return signal


def features(signal):
    if signal.shape!=(660,3) or not np.isfinite(signal).all():
        raise ValueError("invalid sensor window")
    table = np.rint(signal[:,0]*2000/9.81)*.5
    start = np.median(table[:60])
    bins = np.median(table[310:].reshape(35,10),axis=1)
    return np.r_[bins,bins-start]


def candidate(signal):
    # Only the pre-clamp and plateau windows are consumed by the frozen gate.
    if signal.shape!=(660,3) or not np.isfinite(signal).all():
        return False
    raw = np.zeros((base.END,3))
    raw[90:750] = signal
    return base.decision(raw,"nominal")["admit"]


def fit(x,y,depth=0):
    n = len(y)
    positive = int(y.sum())
    node = dict(n=n,pads=positive)
    if depth>=3 or n<8 or positive in (0,n):
        return node

    def impurity(count,pads):
        return 2*pads*(count-pads)/count

    best = impurity(n,positive)
    selected = None
    for j in range(x.shape[1]):
        values = np.unique(x[:,j])
        for cut in (values[:-1]+values[1:])/2:
            mask = x[:,j]<=cut
            count = int(mask.sum())
            if min(count,n-count)<4:
                continue
            hits = int(y[mask].sum())
            loss = impurity(count,hits)+impurity(n-count,positive-hits)
            if loss<best-1e-12:
                best = loss
                selected = j,float(cut),mask
    if selected is not None:
        j,cut,mask = selected
        node.update(feature=j,cut=cut,left=fit(x[mask],y[mask],depth+1),
                    right=fit(x[~mask],y[~mask],depth+1))
    return node


def predict(tree,signal):
    if not candidate(signal):
        return False
    x = features(signal)
    while "feature" in tree:
        tree = tree["left"] if x[tree["feature"]]<=tree["cut"] else tree["right"]
    return tree["pads"]==0


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def train(root):
    folder = sim.ROOT/"dev"
    paths = sorted(folder.glob("*.xz"))
    x,y = [],[]
    for p,expected in zip(paths,sim.jobs("dev"),strict=True):
        job,z = base.load(p)
        if tuple(job)!=expected:
            raise ValueError("training cohort drift")
        for key in STREAMS[:2]:
            signal = observe(job,z,key)
            if candidate(signal):
                x.append(features(signal))
                y.append(bool(job[-2]))
    sources = [Path(__file__),Path(sim.__file__),Path(base.__file__),root/"PROTOCOL.md",*paths]
    return dict(tree=fit(np.asarray(x),np.asarray(y)),inputs={p.name:digest(p) for p in sources})


def evaluate(job,z,tree):
    physical = sim.evaluate(job,z)
    out = dict(job=list(job),physical=physical["physical"],co_lift=physical["co_lift"])
    for k in STREAMS:
        signal = observe(job,z,k)
        out[k] = dict(rule=candidate(signal),tree=predict(tree,signal))
    return out


def stats(cases):
    out = {}
    for k in STREAMS:
        result = {}
        for mode in ("rule","tree"):
            hits = sum(c[k][mode] and c["job"][-2]==0 for c in cases)
            wrong = sum(c[k][mode] and c["job"][-2]!=0 for c in cases)
            result[mode] = dict(correct=hits,wrong=wrong,reject=len(cases)-hits-wrong)
        result.update(avoided=result["rule"]["wrong"]-result["tree"]["wrong"],
                      lost=result["rule"]["correct"]-result["tree"]["correct"])
        out[k] = result
    return out


def analyze(rows,split,tree):
    if [tuple(j) for j,z in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases = [evaluate(j,z,tree) for j,z in rows]
    total = stats(cases)
    passed = (all(not r["tree"]["wrong"] and r["tree"]["correct"]>=.75*len(cases)/7
                  for r in total.values()) and total["empty"]["avoided"]>0)
    return dict(cases=cases,total=total,passed=passed,
                physical=sum(c["physical"] for c in cases),co_lift=sum(c["co_lift"] for c in cases),
                seeds={str(s):stats([c for c in cases if c["job"][0]==s]) for s in SEEDS[split]},
                support={f"{p}_{k}":stats([c for c in cases if c["job"][-2:]==[p,k]])
                         for p in base.PADS for k in sim.LIMITS if p or k=="free"})


def manifest(root):
    return {p.name:digest(p) for p in [root/"model.json",root/"dev/summary.json",
                                      *sorted((root/"dev").glob("*.xz"))]}


def run(root,split,action):
    path = root/"model.json"
    model = train(root)
    if action=="train":
        base.write(path,model)
        print(model["tree"])
        return
    if model!=json.loads(path.read_bytes()):
        raise ValueError("model drift")
    if split=="holdout":
        if not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
            raise ValueError("development gate failed")
        if manifest(root)!=json.loads((root/"frozen.json").read_bytes()):
            raise ValueError("frozen inputs changed")
    folder = root/split
    if action=="collect":
        folder.mkdir()
        for i,j in enumerate(jobs(split)):
            base.store(folder/f"{i:03}.xz",j,sim.simulate(j))
    result = analyze([base.load(p) for p in sorted(folder.glob("*.xz"))],split,model["tree"])
    report = folder/"summary.json"
    if action=="collect":
        base.write(report,result)
        if split=="dev" and result["passed"]:
            base.write(root/"frozen.json",manifest(root))
    elif json.loads(report.read_bytes())!=result:
        raise ValueError("replay drift")
    print(split,result["physical"],result["co_lift"],result["passed"],result["total"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("train","collect","verify"))
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--split",choices=SEEDS,default="dev")
    opts = parser.parse_args()
    run(opts.root,opts.split,opts.action)
