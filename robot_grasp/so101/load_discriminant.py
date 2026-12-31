"""Learn an offline discriminant from previously published paired support data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import load_fusion as f

j = f.j
ROOT = Path("experiments/load_discriminant")
SEEDS = {"dev":range(9241000,9241004), "holdout":range(9240100,9240112)}
OBJECTS = {"dev":(("box",35,41), ("box",46,52), ("cylinder",43,49)),
           "holdout":(("box",33,39), ("box",42,48), ("box",51,57),
                      ("cylinder",39,45), ("cylinder",48,54))}
TRAIN = ("nominal","stress","drift","shared_drift")


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in j.old.MASSES for mu in j.old.SURFACES[split]]


def features(obs):
    values = []
    for key in ("joint","pads"):
        z = obs[key]
        if z is None:
            return None
        values.extend((1000*z["center"],1000*(z["upper"]-z["center"])))
    return values if np.isfinite(values).all() else None


def score(model, x):
    return float((np.asarray(x)-model["midpoint"])@model["weight"])


def fit(x, labels):
    groups = [np.asarray(x)[np.asarray(labels)==m] for m in (135,155)]
    if min(map(len,groups))<2 or sum(map(len,groups))!=len(x):
        raise ValueError("invalid classes")
    lo, hi = [v.mean(axis=0) for v in groups]
    residual = np.vstack((groups[0]-lo,groups[1]-hi))
    cov = residual.T@residual/(len(x)-2)
    reg = .9*cov+.1*np.diag(np.diag(cov))+.01*np.eye(4)
    model = dict(weight=np.linalg.solve(reg,hi-lo).tolist(), midpoint=((lo+hi)/2).tolist(),
                 counts=list(map(len,groups)))
    model["threshold"] = min(-3., min(score(model,v) for v in groups[1]))
    return model


def train():
    x, labels = [], []
    for split in ("dev","holdout"):
        data = json.loads((f.ROOT/split/"summary.json").read_bytes())
        for row,args in zip(data["cases"],f.jobs(split),strict=True):
            if tuple(row["args"])!=args or any(args[4] in seeds for seeds in SEEDS.values()):
                raise ValueError("invalid training cohort")
            for stream in TRAIN:
                feat = features(row[stream]["240"])
                if feat is not None:
                    x.append(feat)
                    labels.append(args[-2])
    return fit(x,labels)


def decide(model, obs):
    x = features(obs)
    value = None if x is None else score(model,x)
    return dict(features=x, score=value,
                learned=None if value is None else value<model["threshold"],
                fixed=None if obs["fusion"] is None else obs["fusion"]["upper"]<.145)


def stats(cases, stream, mode):
    pairs = [(x["args"][-2],x[stream][mode]) for x in cases]
    return dict(light=sum(m==135 and v is True for m,v in pairs),
                heavy_as_light=sum(m==155 and v is True for m,v in pairs),
                missing=sum(v is None for _,v in pairs))


def analyze(rows,split,model):
    if [tuple(x["args"]) for x in rows]!=jobs(split):
        raise ValueError("cohort drift")
    for left,right in zip(rows[::2],rows[1::2],strict=True):
        if any(left.get(k)!=right.get(k) for k in ("status","frames","candidate","gate","path_hash")):
            raise ValueError("surface changed plan")
    cases = [dict(args=r["args"], **{s:decide(model,f.evaluate(r,s)["240"]) for s in f.STREAMS}) for r in rows]
    totals = {s:{mode:stats(cases,s,mode) for mode in ("fixed","learned")} for s in f.STREAMS}
    physics = {k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
               for k in ("success","strict","alarm","collision","high","released")}
    passed = f.gate(dict(physics=physics,n=len(rows),totals={
        s:{"240":{"fusion":z["learned"]}} for s,z in totals.items()}))
    if split=="holdout":
        ix = np.random.default_rng(924).integers(12,size=(10000,12))
        for s in TRAIN:
            delta = []
            for k in SEEDS[split]:
                block = [x for x in cases if x["args"][4]==k]
                delta.append(stats(block,s,"learned")["light"]-stats(block,s,"fixed")["light"])
            totals[s]["interval"] = np.quantile(np.array(delta)[ix].sum(1),[.025,.975]).tolist()
    return dict(physics=physics,n=len(rows),totals=totals,passed=passed,cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke","collect","verify"))
    parser.add_argument("--split", choices=tuple(SEEDS), default="dev")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    opt = parser.parse_args()
    root, split = opt.root, opt.split
    if opt.action == "smoke":
        row = f.simulate(("dev","box",35,41,9249001,135,1.), True)
        root.mkdir(parents=True, exist_ok=True)
        j.old.dump(root/"smoke.json", {k:row[k] for k in ("args","parity","trajectory","outcome")})
        print("control parity", row["parity"])
        return
    if split == "holdout" and not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    path = root/"model.json"
    if opt.action=="collect" and split=="dev" and not path.exists():
        root.mkdir(exist_ok=True,parents=True)
        path.write_text(json.dumps(train(),sort_keys=True,allow_nan=False)+"\n",newline="\n")
    model = json.loads(path.read_bytes())
    out = root/split
    if opt.action == "collect":
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("use a new output folder")
        cohort = jobs(split)
        tasks = [(out/f"{i:03}.xz",cohort[i:i+2]) for i in range(0,len(cohort),2)]
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(f.collect,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    summary = analyze(rows, split, model)
    if opt.action == "verify":
        if summary != json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        j.old.dump(out/"summary.json", summary)
    print(summary["physics"], "passed", summary["passed"])


if __name__ == "__main__":
    main()
