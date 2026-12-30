"""When can a tactile classifier distinguish light and heavy rigid items?"""
from pathlib import Path
import argparse
import json

import numpy as np

from robot_grasp.so101 import tactile_drive as t

TIMES = (0, 100, 200, 400)
CHANNELS = {"actual": None, "common135": 135, "common155": 155}


def extract(trace, deadline, channel):
    # The existing sensor features differ only in the eligible phase window.
    eligible = [[x[0], "close" if x[1] == "lift" else x[1], *x[2:6]]
                for x in trace if x[0]+21 <= deadline+1]
    return t.features(eligible, deadline, channel)


def independent(a, b):
    return a[1:4] != b[1:4] and a[4] != b[4]


def predict(args, current, cohort, start):
    if current is None:
        return 155
    train = [(x, f) for x, f in cohort if independent(args, x) and f is not None]
    if len(train) < t.NEIGHBORS:
        raise ValueError("insufficient independent data")
    z = np.array([f[start:] for _, f in train])
    dist = (((z-current[start:])/np.maximum(z.std(axis=0), 1e-8))**2).sum(axis=1)
    ix = np.argsort(dist, kind="stable")[:t.NEIGHBORS]
    votes = sum(train[i][0][-1] == 155 for i in ix)
    return 155 if 2*votes > t.NEIGHBORS else 135


def sample(row, args):
    if "drive95" not in t.d.case(row, args):
        raise ValueError("missing reference")
    r = t.a.run_of(row, "drive95")
    info = r["intervention"]
    close = info["planned"]["close"]
    end = close + max(TIMES)//2
    if (r["stop"] or (info["abort"] or {}).get("step", end+1) <= end
            or info["planned"]["lift"] < end or r["telemetry"]["trace"][-1][0] < end):
        raise ValueError("incomplete lift")
    result = {"args": args}
    trace = r["telemetry"]["trace"]
    for name, m in CHANNELS.items():
        channel = t.d.c.t.d.n.v.channel((*args[:-1], m or args[-1]))
        result[name] = {ms: extract(trace, close+ms//2, channel) for ms in TIMES}
    if result["actual"][0] != t.observe(row, args):
        raise ValueError("closed observation drift")
    return result


def evaluate(data):
    seeds = sorted({r["args"][4] for r in data})
    bootstrap = np.random.default_rng(915).integers(len(seeds), size=(10000, len(seeds)))
    reports = {}
    for name in CHANNELS:
        for kind, start in t.POLICIES.items():
            result = reports[name+"_"+kind] = {}
            for ms in TIMES:
                cohort = [(r["args"], r[name][ms]) for r in data]
                truth = np.array([args[-1] for args, f in cohort])
                pred = np.array([predict(args, f, cohort, start) for args, f in cohort])
                ok = (pred == truth).astype(int)
                if ms == 0:
                    baseline = ok
                delta = ok-baseline
                blocks = np.array([sum(v for v,(x,f) in zip(delta,cohort) if x[4] == k)
                                   for k in seeds])
                interval = np.quantile(blocks[bootstrap].sum(axis=1), [.025,.975])
                result[ms] = dict(predictions=pred.tolist(), correct=int(ok.sum()),
                                  heavy_as_light=int((pred < truth).sum()),
                                  light_as_heavy=int((pred > truth).sum()),
                                  missing=sum(f is None for args,f in cohort),
                                  delta=int(delta.sum()), interval=interval.tolist())
    return reports


def replay(split):
    root = t.ROOT/split
    data = [sample(row, args) for row,args in zip(t.a.shards(root), t.jobs(split), strict=True)]
    return dict(cases=data, results=evaluate(data) if split == "holdout" else {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "holdout"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    (opt.out/"summary.json").write_text(json.dumps(replay(opt.split), allow_nan=False,
                                                   sort_keys=True)+"\n", newline="\n")
