"""R2: compare three frozen 30-attempt sampling allocations."""
import argparse
import json
from pathlib import Path

import numpy as np

from robot_grasp.robots import continuous_transfer as ct
from robot_grasp.robots import transfer_ppo as v020
from robot_grasp.so101 import azimuth_support as az, yaw_residual as yr

DESIGNS = ("repeated", "mixed", "coverage")
TARGETS = ("bottle", "mug")
DRAWS = range(3)
TEST = tuple(range(5590100, 5590112))
LOW, CENTER, HIGH = az.PROBE_ACTIONS
MIX = (0., .35, -.35, .35)


def plan(design, draw):
    if design not in DESIGNS or draw not in DRAWS:
        raise ValueError("Unknown allocation")
    base = 5591000 + 10 * draw
    for item in ct.ITEMS:
        start = base + int(item == "mug")
        n = 3 if design == "coverage" and item in TARGETS else 2
        middle = MIX if design == "mixed" and item in TARGETS else CENTER
        actions = (LOW, HIGH) if n == 3 else (LOW, middle, HIGH)
        for seed in range(start, start + n):
            yield from ((item, seed, action) for action in actions)


def keys():
    return sorted(set().union(*(set(plan(d, i)) for d in DESIGNS for i in DRAWS)))


def collect(job):
    item, jobs = job
    trial = ct.ContinuousTrial(ct.TARGET, item)
    rows = []
    for _, seed, action in jobs:
        trial.reset(seed, True)
        rows.append(trial.evaluate(np.asarray(action)))
    return rows


def checked_index(rows):
    index = {(r["item"], r["seed"], tuple(r["action"])): r for r in rows}
    if len(index) != len(rows) or set(index) != set(keys()):
        raise ValueError("Training archive does not match the frozen design")
    fixtures = {}
    for r in rows:
        key = r["item"], r["seed"]
        fixture = r["start"], r["yaw"], r["pose_error_m_deg"]
        if r["robot"] != ct.TARGET or fixtures.setdefault(key, fixture) != fixture:
            raise ValueError("Nonpaired support fixture")
    return index


def beta_fit(contrasts, omit=None):
    blocks = {}
    for a in contrasts:
        if a["seed"] != omit:
            blocks.setdefault(a["item"], []).append((a["heading"], a["slope"]))
    num, den, bounds = 0., 0., {}
    for item, samples in blocks.items():
        h, y = np.asarray(samples).T
        bounds[item] = [float(min(h)), float(max(h))]
        x, z = h - h.mean(), y - y.mean()
        num += float(x @ z)
        den += float(x @ x)
    return dict(beta=num/(2*den) if den else 0., ridge=den, bounds=bounds)


def fit(index, w, design, draw):
    groups = {}
    for item, seed, action in plan(design, draw):
        groups.setdefault((item, seed), []).append(index[item, seed, action])
    xs, yy, contrasts = [], [], []
    for (item, seed), rows in groups.items():
        ctx = ct.context_row(rows[0])
        actions = np.asarray([r["action"] for r in rows])
        local = ct.features(ctx, actions, local=True)
        residual = np.asarray([ct.reward(r) for r in rows]) - ct.features(ctx, actions) @ w
        xs.append(local - local.mean(axis=0))
        yy.append(residual - residual.mean())
        contrasts.append(dict(item=item, seed=seed, heading=float(ctx[1][2]),
                              slope=az.symmetric_slope(residual)))
    local = az.ablate_pose(np.vstack(xs), np.concatenate(yy))
    yaw = beta_fit(contrasts)
    omit = {str(s): beta_fit(contrasts, s)["beta"] for _, s in groups}
    return dict(local=local.tolist(), yaw=yaw, omit=omit, contrasts=contrasts)


def evaluate(job):
    item, seeds, source, fits = job
    arm = ct.ContinuousTrial(ct.TARGET, item)
    base = ct.Trial(ct.TARGET, item)
    rows = []
    for seed in seeds:
        arm.reset(seed, True)
        obs = arm.observe()
        ctx = ct.context(ct.TARGET, item, obs["pick_xy_m"], obs["yaw_deg"])
        choices = [("zero", ct.infer(ctx, {"source": source}, "zero"), {})]
        for name, p in fits.items():
            local = np.asarray(p["local"])
            a = ct.infer(ctx, {"source": source, name: local}, name)
            modified, extra = yr.adjust(ctx, item, a, p["yaw"], source, local)
            choices.append((name, modified, extra))
        seen = {}
        for name, a, extra in choices:
            key = tuple(a)
            if key not in seen:
                arm.reset(seed, True)
                seen[key] = arm.evaluate(a)
            rows.append(dict(seen[key], mode=name, **extra))
        base.reset(seed, True)
        list(base.run(v020.GRIPS[v020.choose(base, "rule", None)]))
        rows.append(dict(base.score, mode="v020_rule"))
    print("holdout", item, seeds, flush=True)
    return rows


def check_results(rows, names):
    modes = {*names, "zero", "v020_rule"}
    expected = {(i, s, m) for i in ct.ITEMS for s in TEST for m in modes}
    seen, fixtures = set(), {}
    for r in rows:
        scene = r["item"], r["seed"]
        key = (*scene, r["mode"])
        fixture = r["start"], r["yaw"], r["pose_error_m_deg"]
        if r["robot"] != ct.TARGET or key in seen or fixtures.setdefault(scene, fixture) != fixture:
            raise ValueError("Duplicate or unmatched evaluation fixture")
        seen.add(key)
    if seen != expected:
        raise ValueError("Incomplete holdout")


def summary(rows, fits):
    by = {(r["mode"], r["seed"], r["item"]): r for r in rows}
    out = {}
    for name in sorted({r["mode"] for r in rows}):
        out[name] = {}
        for label, items in [("all", ct.ITEMS), *((i, (i,)) for i in ct.ITEMS)]:
            ss = [by[name,s,i] for s in TEST for i in items]
            out[name][label] = dict(n=len(ss), success=sum(r["success"] for r in ss),
                                    collision=sum(r["collision"] for r in ss),
                                    damage=sum(r["reason"]=="damage" for r in ss),
                                    ik=sum(r["reason"]=="IK" for r in ss),
                                    capped=sum(r.get("cap_hit", False) for r in ss))
    paired = {}
    for name in fits:
        d, j = name.rsplit("_", 1)
        if d == "repeated":
            continue
        aa, bb = ([[int(by[n,s,i]["success"]) for i in ct.ITEMS] for s in TEST]
                  for n in (name, "repeated_"+j))
        delta = np.asarray(aa) - np.asarray(bb)
        boot = np.random.default_rng(4701).integers(0,len(TEST),size=(5000,len(TEST)))
        paired[name] = dict(gained=int((delta>0).sum()), lost=int((delta<0).sum()),
                            delta_by_fixture=delta.sum(axis=1).tolist(),
                            bootstrap_pctpt=(100*np.quantile(delta[boot].mean(axis=(1,2)),[.025,.975])).tolist())
    return dict(outcomes=out, paired_vs_repeated=paired)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("collect", "evaluate", "summarize", "all"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    def load(name):
        return json.loads((out/name).read_text(encoding="utf-8"))
    if args.step in ("collect","all"):
        jobs = [(i,[r for r in keys() if r[0]==i]) for i in ct.ITEMS]
        probes = ct.flatten(collect,jobs,args.workers)
        checked_index(probes)
        ct.write_json(out/"support.json",probes)
    if args.step in ("evaluate","all"):
        idx = checked_index(load("support.json"))
        source = json.loads((ct.OUT/"source.json").read_text(encoding="utf-8"))
        x,y = ct.matrix(source,False)
        w = ct.ridge(x,y,14.)
        fits = {f"{d}_{j}":fit(idx,w,d,j) for d in DESIGNS for j in DRAWS}
        ct.write_json(out/"fits.json",dict(source=w.tolist(),actors=fits))
        jobs = [(i,TEST[j:j+3],w,fits) for i in ct.ITEMS for j in range(0,len(TEST),3)]
        rows = ct.flatten(evaluate,jobs,args.workers)
        check_results(rows,fits)
        ct.write_json(out/"holdout.json",rows)
    if args.step in ("evaluate","summarize","all"):
        rows, fits = load("holdout.json"), load("fits.json")["actors"]
        check_results(rows,fits)
        ct.write_json(out/"summary.json",summary(rows,fits))


if __name__=="__main__":
    main()
