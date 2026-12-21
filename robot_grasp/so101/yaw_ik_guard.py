"""Opt-in pre-execution reachability fallback for the bounded yaw residual."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from robot_grasp.robots import continuous_transfer as ct
from robot_grasp.robots.continuous_control import decode
from robot_grasp.so101 import yaw_residual as yaw

SEEDS = tuple(range(5580100, 5580112))
DEV_SEED = 5570101
STAGES = ("approach", "lower", "close", "lift", "carry", "place", "release", "retreat")


def probe(trial, seed, action):
    trial.reset(seed, True)
    trial.action = decode(action)
    stages = []
    error = None
    try:
        for stage, _ in trial.plan():
            stages.append(stage)
    except ValueError as exc:
        if not str(exc).startswith("IK at"):
            raise
        error = str(exc)
    if error is None and tuple(stages) != STAGES:
        raise RuntimeError("Planner did not check all stages")
    if trial.d.time != 0:
        raise RuntimeError("Reachability probe advanced physics")
    return dict(reachable=error is None, completed=stages, ik_error=error)


def choose(base, adjusted, base_plan, adjusted_plan):
    if adjusted_plan["reachable"]:
        return adjusted, "adjusted"
    if base_plan["reachable"]:
        return base, "base_fallback"
    return base, "both_infeasible"


def inputs():
    source, archive, measured = [json.loads(p.read_text(encoding="utf-8"))
                                 for p in (ct.OUT/"source.json", ct.OUT/"support.json", yaw.INPUT)]
    weights, diag = yaw.az.fit_probes(source, archive, measured)
    return weights, yaw.estimate(measured, diag)


def evaluate(job):
    item, seeds, draws, weights, fits, split = job
    shadow, sim = ct.ContinuousTrial(ct.TARGET, item), ct.ContinuousTrial(ct.TARGET, item)
    rule = ct.Trial(ct.TARGET, item)
    rows = []
    for seed in seeds:
        shadow.reset(seed, True)
        obs = shadow.observe()
        ctx = ct.context(ct.TARGET, item, obs["pick_xy_m"], obs["yaw_deg"])
        plans, physical = {}, {}

        def key(a):
            return tuple(float(x) for x in a)

        def plan(a):
            if key(a) not in plans:
                plans[key(a)] = probe(shadow, seed, a)
            return plans[key(a)]

        def score(a):
            if key(a) not in physical:
                sim.reset(seed, True)
                physical[key(a)] = sim.evaluate(a)
            return physical[key(a)]

        for i in draws:
            mode = f"yaw_nopose_{i}"
            base = ct.infer(ctx, weights, mode)
            adjusted, delta = yaw.adjust(ctx, item, base, fits[i], weights["source"], weights[mode])
            bp, ap = plan(base), plan(adjusted)
            guarded, route = choose(base, adjusted, bp, ap)
            for name, a, meta in (("base",base,bp),("adjusted",adjusted,ap),("guarded",guarded,plan(guarded))):
                outcome = score(a)
                if meta["reachable"] != (outcome["reason"] != "IK"):
                    raise RuntimeError("Stock planner reachability mismatch")
                rows.append(dict(outcome, split=split, draw=i, arm_policy=name, route=route,
                                 reachability=meta, adjustment=delta))
        if split=="fresh":
            rule.reset(seed, True)
            list(rule.run(.435))
            rows.append(dict(rule.score, split=split, draw=None, arm_policy="v020_rule"))
    print(split,item,seeds,len(rows),flush=True)
    return rows


def validate(rows):
    expected = {(s,i,d,p) for s in SEEDS for i in ct.ITEMS
                for d in range(3) for p in ("base","adjusted","guarded")}
    expected |= {(s,i,None,"v020_rule") for s in SEEDS for i in ct.ITEMS}
    fresh = {(r["seed"],r["item"],r["draw"],r["arm_policy"]): r for r in rows if r["split"]=="fresh"}
    if fresh.keys() != expected or len(rows)!=len(expected)+6:
        raise ValueError("Incomplete fresh or development outcome keys")
    fixtures = {}
    for row in rows:
        key = (row["seed"],row["item"])
        view = (row["start"],row["yaw"],row["pose_error_m_deg"])
        if row["robot"] != ct.TARGET or fixtures.setdefault(key,view)!=view:
            raise ValueError("Unequal fixture/noise")
    for key,r in fresh.items():
        if key[-1] != "guarded":
            continue
        base = fresh[(*key[:-1],"base")]
        adj = fresh[(*key[:-1],"adjusted")]
        selected = adj if adj["reachability"]["reachable"] else base
        if any(r[k]!=selected[k] for k in ("action","success","collision","reason","seconds")):
            raise ValueError("Guard did not reproduce chosen action")
    dev = {(r["item"],r["arm_policy"]): r for r in rows if r["split"]=="development"}
    for item in ("ball","egg"):
        if not (dev[item,"base"]["success"] and dev[item,"guarded"]["success"]
                and dev[item,"guarded"]["route"]=="base_fallback"
                and dev[item,"adjusted"]["reason"]=="IK" and dev[item,"adjusted"]["seconds"]==0):
            raise ValueError("Known regression replay did not match")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    weights, fits = inputs()
    jobs = [(i,(DEV_SEED,), (2,), weights, fits,"development") for i in ("ball","egg")]
    jobs += [(i,SEEDS[j:j+3], (0,1,2), weights, fits,"fresh")
             for i in ct.ITEMS for j in range(0,len(SEEDS),3)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for seq in pool.map(evaluate,jobs) for r in seq]
    validate(rows)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    ct.write_json(args.out, rows)


if __name__=="__main__":
    main()
