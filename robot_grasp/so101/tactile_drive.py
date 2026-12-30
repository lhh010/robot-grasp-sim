"""Offline, prefix-only force selection on physically paired rigid loads."""
from collections import Counter
from pathlib import Path
import json

import numpy as np

from robot_grasp.so101 import surface_drive as s

d, a = s.d, s.a
ROOT = Path("experiments/tactile_drive")
SEEDS = {"dev": range(9141000, 9141002), "holdout": range(9140100, 9140112)}
OBJECTS = {
    "dev": [("box", 36, 38), ("cylinder", 50, 52)],
    "holdout": [("box", 34, 36), ("box", 38, 40), ("box", 43, 45),
                ("cylinder", 40, 42), ("cylinder", 52, 54)],
}
POLICIES = {"tactile": 0, "force": 2}
MODES = d.MODES + tuple(POLICIES)
NEIGHBORS = 15


def jobs(split):
    return [(split, shape, w, h, k, m) for k in SEEDS[split]
            for shape, w, h in OBJECTS[split] for m in (135, 155)]


def features(trace, end, channel):
    keep, noise, gap = channel
    values = []
    for j, x in enumerate(trace):
        if x[0]+21 > end+1:
            break
        if x[1] == "close" and x[0] > end-150 and keep[j]:
            lo, hi = sorted(np.maximum(0., np.asarray(x[2:4])+noise[j]))
            values.append((x[5]+gap[j], lo, hi))
    if len(values) < 3:
        return None
    q1, med, q3 = np.quantile(values, [.25, .50, .75], axis=0)
    return np.stack([med, q3-q1], axis=1).ravel().tolist()


def observe(row, args):
    run = a.run_of(row, "guard")
    return features(run["telemetry"]["trace"], run["intervention"]["planned"]["close"],
                    d.c.t.d.n.v.channel(args))


def train():
    rows, labels, counts = [], [], {}
    reserved = set(SEEDS["dev"]) | set(SEEDS["holdout"])
    for name, module in [("rigid_drive", d), ("surface_drive", s)]:
        count = 0
        raw = a.shards(Path("experiments")/name/"holdout")
        for record, args in zip(raw, module.jobs("holdout"), strict=True):
            if args[4] in reserved:
                raise ValueError("training seed overlaps evaluation")
            row = record if module is d else record["original"]
            x = d.case(row, args)
            if "guard" not in x:
                continue
            f = observe(row, args)
            if f is not None:
                rows.append(f)
                labels.append([bool(x[m]["strict"]) for m in d.MODES])
                count += 1
        counts[name] = count
    if len(rows) < NEIGHBORS:
        raise ValueError("insufficient data")
    return dict(rows=rows, labels=labels, counts=counts,
                scale=np.maximum(np.std(rows, axis=0), 1e-8).tolist())


def select(model, f, start):
    if f is None or not np.isfinite(f).all():
        return "drive95"
    z = (np.asarray(model["rows"])-f)/model["scale"]
    dist = (z[:, start:]**2).sum(axis=1)
    ids = np.argsort(dist, kind="stable")[:NEIGHBORS]
    if len(ids) < NEIGHBORS:
        raise ValueError("missing neighbors")
    ok = np.asarray(model["labels"])[ids].all(axis=0)
    return next((m for i,m in enumerate(d.MODES[:2]) if ok[i]), "drive95")


def score(model, row, args):
    x = d.case(row, args)
    if "guard" not in x:
        return x
    f = observe(row, args)
    x["features"] = f
    x["choices"] = {m: select(model, f, start) for m, start in POLICIES.items()}
    for m in d.MODES:
        x[m]["normal_Ns"] = a.run_of(row, m)["normal_Ns"]
    for m, chosen in x["choices"].items():
        x[m] = x[chosen]
    return x


def analyze(rows, expected):
    model = json.loads((ROOT/"model.json").read_bytes())
    cases = [score(model, row, args) for row, args in zip(rows, expected, strict=True)]
    def stats(group):
        contrasts = [(m, "drive95") for m in MODES if m != "drive95"]
        report = a.report(group, MODES, contrasts, 914)
        report["actual"] = report["paired"] * len(d.MODES)
        accepted = [x for x in group if "guard" in x]
        for m in MODES:
            common = [x for x in accepted if x[m]["strict"] and x["drive95"]["strict"]]
            report["totals"][m].update(
                chosen=Counter(x["choices"].get(m, m) for x in accepted),
                common=len(common),
                mean_Ns=float(np.mean([x[m]["normal_Ns"] for x in common])) if common else None,
                reference_Ns=float(np.mean([x["drive95"]["normal_Ns"] for x in common])) if common else None)
        return report
    return dict(cases=cases, total=stats(cases),
                groups={str(m):stats([x for x in cases if x["args"][-1] == m]) for m in (135,155)})


if __name__ == "__main__":
    a.main(d.collect, jobs, analyze, train)
