"""Compare paired equal-budget support draws on fresh SO-101 fixture blocks."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot_grasp.robots import continuous_transfer as ct
from robot_grasp.robots import transfer_ppo as baseline

SEEDS = tuple(range(5530100, 5530112))
BASE_MODES = ("rule", "transfer", "shared")


def fit_draws(source, support):
    weights = ct.fit(source, support)
    counts = Counter((r["seed"], r["item"]) for r in support)
    expected = {(s, i): 6 for s in ct.SUPPORT_SEEDS for i in ct.ITEMS}
    if counts != expected:
        raise ValueError("Each support draw needs exactly six attempts per item")
    for seed in ct.SUPPORT_SEEDS:
        rows = [r for r in support if r["seed"] == seed]
        for item in ct.ITEMS:
            expected_actions = ct.actions(ct.TARGET, item, seed)
            observed_actions = np.array([r["action"] for r in rows if r["item"] == item])
            if {tuple(a) for a in expected_actions} != {tuple(a) for a in observed_actions}:
                raise ValueError(f"Unexpected or duplicate support actions: {seed} {item}")
        shared, rewards = ct.matrix(rows, False)
        local, _ = ct.matrix(rows, True)
        weights[f"adapt_5_{seed}"] = ct.ridge(local, rewards - shared @ weights["source"], 8.)
        weights[f"scratch_5_{seed}"] = ct.ridge(local, rewards, 8.)
    del weights["adapt_5"]
    return weights


def evaluate(job):
    item, seeds, weights = job
    continuous, discrete = ct.ContinuousTrial(ct.TARGET, item), ct.Trial(ct.TARGET, item)
    models = baseline.load_models()
    rows = []
    names = ("zero", *(key for key in weights if key != "source"))
    for seed in seeds:
        continuous.reset(seed, True)
        obs = continuous.observe()
        ctx = ct.context(ct.TARGET, item, obs["pick_xy_m"], obs["yaw_deg"])
        for name in names:
            continuous.reset(seed, True)
            action = ct.infer(ctx, weights, name)
            rows.append(dict(continuous.evaluate(action), mode=name, split="fresh_equal_budget"))
        discrete.reset(seed, True)
        decisions = {m: baseline.choose(discrete, m, models) for m in BASE_MODES}
        for choice in sorted(set(decisions.values())):
            discrete.reset(seed, True)
            list(discrete.run(baseline.GRIPS[choice]))
            rows.extend(dict(discrete.score, mode="v020_" + name, split="fresh_equal_budget",
                             grip_N=baseline.GRIPS[choice], grip_index=choice)
                        for name, index in decisions.items() if index == choice)
    print(item, seeds, len(rows), flush=True)
    return rows


def validate(rows, weights):
    modes = {"zero", *(key for key in weights if key != "source"),
             *("v020_" + name for name in BASE_MODES)}
    expected = {(i, s, m) for i in ct.ITEMS for s in SEEDS for m in modes}
    keys = [(r["item"], r["seed"], r["mode"]) for r in rows]
    if set(keys) != expected or len(keys) != len(expected):
        raise ValueError("Missing, unexpected or duplicate benchmark outcome")
    if any(r["robot"] != ct.TARGET for r in rows):
        raise ValueError("Unexpected arm on SO-101 holdout")
    fixtures = {}
    for row in rows:
        key = (row["seed"], row["item"])
        fixture = (row["start"], row["yaw"], row["pose_error_m_deg"])
        if fixtures.setdefault(key, fixture) != fixture:
            raise ValueError(f"Unequal fixtures or observations for {key}")
    if set(SEEDS).intersection(ct.SOURCE_SEEDS):
        raise ValueError("Source and benchmark overlap")
    if set(SEEDS).intersection(set(ct.SUPPORT_SEEDS) | set(ct.FRESH_SEEDS) | set(ct.TEST) | set(baseline.TRAIN)):
        raise ValueError("Benchmark fixture blocks overlap a previous split")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    source, support = [json.loads((ct.OUT / f"{name}.json").read_text(encoding="utf-8"))
                       for name in ("source", "support")]
    weights = fit_draws(source, support)
    jobs = [(i, SEEDS[j:j+3], weights) for i in ct.ITEMS for j in range(0, len(SEEDS), 3)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [record for batch in pool.map(evaluate, jobs) for record in batch]
    validate(rows, weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ct.write_json(args.out, rows)


if __name__ == "__main__":
    main()
