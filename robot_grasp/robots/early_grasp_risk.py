"""Predict strict failure at lift +100 ms without intervening in the trajectory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from robot_grasp.robots import novel_physics as p

DIMS = ((51,23,18),(56,26,19),(53,28,20),(64,33,22),(69,39,26))
SEEDS = range(6010100,6010112)
TRAIN = Path("experiments/novel_physics/dev")
ROOT = Path("experiments/early_grasp_risk")
MODELS = ("vision","close","lift")
BASIC = ("so101","grip","top","span","anisotropy","yaw","dx","dy")
TOUCH = tuple(f"{k}_{ms}" for ms in range(20,101,20) for k in ("min","difference"))+("bilateral","last_error")


def feature_names(mode):
    return list(BASIC)+[f"{phase}_{k}" for phase in MODELS[1:MODELS.index(mode)+1] for k in TOUCH]


def sensor_window(samples):
    if len(samples)!=50:
        raise ValueError("expected 100 ms of 2 ms samples")
    values = np.asarray([s["normal"] for s in samples[9::10]],dtype=float)
    if values.shape!=(5,2) or not np.isfinite(values).all():
        raise ValueError("bad bilateral sample")
    return values


def inputs(obs,arm,grip,windows,mode):
    candidate = obs["candidate"]
    depth = obs["observation"]
    dx,dy = np.asarray(candidate["xy_m"])-p.pick.vision.CAM[:2]
    x = [float(arm=="so101"),grip,depth["top_m"],candidate["raw_span_m"],
         depth["anisotropy"],candidate["yaw_deg"],dx,dy]
    for phase in MODELS[1:MODELS.index(mode)+1]:
        values = sensor_window(windows[phase])
        minimum = values.min(axis=1)
        x.extend(np.column_stack((minimum,abs(values[:,0]-values[:,1]))).ravel())
        x.extend([np.mean(minimum>.01),minimum[-1]-grip])
    return np.asarray(x,dtype=float)


def examples(rows):
    for row in rows:
        for arm in p.cal.ARMS:
            for physics in p.PHYSICS:
                for run in row["arms"][arm]["values"].get(physics,[]):
                    yield row["input"],arm,physics,run


def logistic(z):
    return 1./(1.+np.exp(-np.clip(z,-60,60)))


def fit(rows,mode):
    x = np.stack([inputs(o,a,r["grip"],r["windows"],mode) for o,a,_,r in examples(rows)])
    y = np.asarray([not r["result"]["success"] for _,_,_,r in examples(rows)],float)
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0),1e-4)
    design = np.column_stack((np.ones(len(x)),(x-center)/scale))
    w = np.zeros(design.shape[1])
    for _ in range(1500):
        err = logistic(design@w)-y
        grad = (design.T@err)/len(x)
        grad[1:] += .01*w[1:]
        w -= .08*grad
    return dict(features=feature_names(mode),n=len(y),failures=int(y.sum()),center=center.tolist(),
                scale=scale.tolist(),weights=w.tolist())


def predict(model,x):
    w = np.asarray(model["weights"])
    return float(logistic(w[0]+((x-model["center"])/model["scale"])@w[1:]))


def train():
    rows = p.cal.load(TRAIN)
    p.validate(rows,"dev")
    return {name:fit(rows,name) for name in MODELS}


def job(args):
    i,start,out = args
    p.collect_pair(f"risk_{i}",DIMS[i],SEEDS[start:start+2],out,start)


def collect(out,workers):
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(i,j,out) for i in range(len(DIMS)) for j in range(0,len(SEEDS),2)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(job,jobs))


def write(path,value):
    path.write_text(json.dumps(value,sort_keys=True,allow_nan=False,indent=2)+"\n",encoding="utf8",newline="\n")


MODEL_DIGEST = "1ec6a66b73cfe2aedeb1a491abeeac81c3998fb3f6342976d3d301883f0a8b5b"


def frozen(path=ROOT/"models.json"):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MODEL_DIGEST:
        raise ValueError("unexpected risk coefficients")
    return json.loads(raw)


def score(rows,models):
    records = []
    for o,a,k,r in examples(rows):
        w = r["windows"]
        predictions = {m:predict(models[m],inputs(o,a,r["grip"],w,m)) for m in MODELS}
        predictions["rule"] = float(min(sensor_window(w["lift"])[-1])<=.01)
        records.append(dict(seed=o["seed"],identity=o["identity"],arm=a,physics=k,grip=r["grip"],
                            failed=not r["result"]["success"],predictions=predictions))
    return records


def metrics(records):
    if not records:
        return dict(n=0)
    y = np.array([r["failed"] for r in records],bool)
    result = dict(n=len(y),failures=int(y.sum()))
    for m in ("rule",*MODELS):
        risk = np.array([r["predictions"][m] for r in records])
        positive = risk>=.5
        result[m] = dict(brier=float(np.mean((risk-y)**2)),alarms=int(positive.sum()),
                         false_alarm=int((positive&~y).sum()),miss=int((~positive&y).sum()),
                         recall=float(positive[y].mean()) if y.any() else None)
    return result


def interval(records):
    # Resample complete seed blocks, keeping all matching arms, objects and physics together.
    blocks = np.zeros((len(SEEDS),2))
    for r in records:
        q = r["predictions"]
        y = int(r["failed"])
        blocks[SEEDS.index(r["seed"])] += [(q["lift"]-y)**2-(q["vision"]-y)**2,1]
    sample = np.random.default_rng(6010).integers(len(SEEDS),size=(10000,len(SEEDS)))
    values = blocks[sample].sum(axis=1)
    if np.any(values[:,1]==0):
        return None
    return np.quantile(values[:,0]/values[:,1],[.025,.975]).tolist()


def evaluate(rows,models):
    expected = {(f"risk_{i}",s):dims for i,dims in enumerate(DIMS) for s in SEEDS}
    p.validate_pairs(rows,expected)
    records = score(rows,models)
    assigned = len(rows)*len(p.cal.ARMS)*len(p.PHYSICS)*len(p.GRIPS)
    summary = dict(assigned=assigned,rejected=assigned-len(records),all=metrics(records),
                   delta_brier_interval=interval(records),model_sha256=MODEL_DIGEST)
    for field in ("identity","arm","physics","grip","seed"):
        summary["by_"+field] = {str(k):metrics([r for r in records if r[field]==k])
                                for k in sorted({r[field] for r in records})}
    summary["conditions"] = {f"{a}_{k}_{g}":metrics([r for r in records if
        (r["arm"],r["physics"],r["grip"])==(a,k,g)])
        for a in p.cal.ARMS for k in p.PHYSICS for g in p.GRIPS}
    return summary,records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train",action="store_true")
    mode.add_argument("--collect",action="store_true")
    mode.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.train:
        write(args.out/"models.json",train())
        return
    models = frozen()
    if args.collect:
        collect(args.out/"holdout",args.workers)
    summary,records = evaluate(p.cal.load(args.read or args.out/"holdout"),models)
    write(args.out/"summary.json",summary)
    write(args.out/"predictions.json",records)


if __name__=="__main__":
    main()
