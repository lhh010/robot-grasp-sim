"""Compare SO-101 local pose feature ablation on paired 30-attempt support draws."""
import argparse
import json
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot_grasp.robots import continuous_transfer as ct
from robot_grasp.robots import transfer_ppo as baseline

SEEDS = tuple(range(5550100, 5550112))
BASE_MODES = ("rule", "transfer", "shared")


ITEMS = ("cube", "ball", "bottle", "egg", "mug")
WITHOUT_LOCAL_POSE = 34


def exploratory_pair(item, seeds):
    """Select strictly from action vectors, not outcome or reward."""
    first, second = [ct.actions(ct.TARGET, item, seed) for seed in seeds]
    np.testing.assert_array_equal(first[:2], second[:2])
    anchor = first[0]
    best_pair, best = None, -np.inf
    for i, j in itertools.product(range(2, 6), repeat=2):
        delta = np.stack((first[1] - anchor, first[i] - anchor, second[j] - anchor))
        volume = np.linalg.det(delta @ delta.T)
        if volume > best + 1e-12:
            best_pair, best = (i, j), volume
    if best_pair is None or best < 1e-12:
        raise ValueError("Missing nonparallel exploratory contrasts")
    return best_pair


def support_index(support):
    if tuple(ct.ITEMS) != ITEMS:
        raise ValueError("Unexpected item order")
    expected = {(s, i): ct.actions(ct.TARGET, i, s) for s in ct.SUPPORT_SEEDS for i in ITEMS}
    location = {k: {tuple(a): j for j, a in enumerate(actions)} for k, actions in expected.items()}
    index = {}
    for r in support:
        k = (r["seed"], r["item"])
        j = location.get(k, {}).get(tuple(r["action"]))
        key = (*k, j)
        if r["robot"] != ct.TARGET or j is None or key in index:
            raise ValueError("Invalid or duplicate archive action")
        index[key] = r
    if len(index) != len(expected) * 6:
        raise ValueError("Incomplete support archive")
    return index


def triplets(index, draw):
    seeds = tuple(ct.SUPPORT_SEEDS)
    if draw not in range(3) or len(seeds) != 3:
        raise ValueError("Unexpected support split")
    for k, item in enumerate(ITEMS):
        pair = tuple(s for i, s in enumerate(seeds) if i != (draw + k) % 3)
        for seed, action in zip(pair, exploratory_pair(item, pair)):
            yield [index[(seed, item, j)] for j in (0, 1, action)]


def matrix_triplets(groups, *, local):
    xx, yy = [], []
    for rows in groups:
        if len(rows) != 3 or len({(r["robot"], r["item"], r["seed"]) for r in rows}) != 1:
            raise ValueError("Expected three actions from one fixture per centered batch")
        x = ct.features(ct.context_row(rows[0]), np.asarray([r["action"] for r in rows]), local=local)
        y = np.asarray([ct.reward(r) for r in rows])
        xx.append(x - x.mean(axis=0))
        yy.append(y - y.mean())
    return np.concatenate(xx), np.concatenate(yy)


def ablate_pose(x, y):
    if x.shape[1] != 46:
        raise ValueError("Unexpected local feature layout")
    short = ct.ridge(x[:, :WITHOUT_LOCAL_POSE], y, 8.)
    return np.pad(short, (0, x.shape[1] - len(short)))


def fit_draws(source, support):
    if {r["robot"] for r in source} != set(ct.SOURCE) or any(r["seed"] not in ct.SOURCE_SEEDS for r in source):
        raise ValueError("Source split leaked")
    x, y = ct.matrix(source, False)
    w = ct.ridge(x, y, 14.)
    index, weights = support_index(support), {"source": w}
    seeds = tuple(ct.SUPPORT_SEEDS)
    for draw in range(3):
        groups = tuple(triplets(index, draw))
        source_x, rewards = matrix_triplets(groups, local=False)
        local_x, _ = matrix_triplets(groups, local=True)
        for fit, target in (("transfer", rewards - source_x @ w), ("scratch", rewards)):
            weights[f"{fit}_pose_{draw}"] = ct.ridge(local_x, target, 8.)
            weights[f"{fit}_nopose_{draw}"] = ablate_pose(local_x, target)
        # Secondary v0.42 mixed assignment reference, not the pose ablation.
        scene_keys = {(seeds[(draw + k) % 3], item) for k, item in enumerate(ITEMS)}
        selected = [r for r in support if (r["seed"], r["item"]) in scene_keys]
        sx, ry = ct.matrix(selected, False)
        lx, _ = ct.matrix(selected, True)
        weights[f"transfer_mixed6_{draw}"] = ct.ridge(lx, ry - sx @ w, 8.)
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
            rows.append(dict(continuous.evaluate(action), mode=name, split="fresh_within_item_pose"))
        discrete.reset(seed, True)
        decisions = {m: baseline.choose(discrete, m, models) for m in BASE_MODES}
        for choice in sorted(set(decisions.values())):
            discrete.reset(seed, True)
            list(discrete.run(baseline.GRIPS[choice]))
            rows.extend(dict(discrete.score, mode="v020_" + name, split="fresh_within_item_pose",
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
    if set(SEEDS).intersection(set(ct.SUPPORT_SEEDS) | set(ct.FRESH_SEEDS) | set(ct.TEST) | set(baseline.TRAIN) | set(range(5530100, 5530112)) | set(range(5540100, 5540112))):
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
