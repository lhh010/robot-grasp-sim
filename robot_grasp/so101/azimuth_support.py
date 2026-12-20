"""Measure repeated SO-101 azimuth contrasts at two poses per item."""
import argparse
import json
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot_grasp.robots import continuous_transfer as ct
from robot_grasp.robots import transfer_ppo as baseline

SEEDS = tuple(range(5560100, 5560112))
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


def fit_archived(source, support):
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
        weights[f"archived_pose_{draw}"] = ct.ridge(local_x, rewards - source_x @ w, 8.)
    return weights


AZIMUTH = .6
PROBE_ACTIONS = ((-AZIMUTH, 0., 0., 0.), (0., 0., 0., 0.), (AZIMUTH, 0., 0., 0.))


def collect_item(item):
    env = ct.ContinuousTrial(ct.TARGET, item)
    rows = []
    for seed in ct.SUPPORT_SEEDS:
        for action in PROBE_ACTIONS:
            env.reset(seed, True)
            rows.append(env.evaluate(action))
    return rows


def probe_draws(rows):
    by_scene = {}
    for r in rows:
        key = (r["seed"], r["item"])
        if r["robot"] != ct.TARGET or key[0] not in ct.SUPPORT_SEEDS or key[1] not in ITEMS:
            raise ValueError("Unexpected probe fixture")
        action = tuple(r["action"])
        if action not in PROBE_ACTIONS or action in by_scene.setdefault(key, {}):
            raise ValueError("Unexpected or duplicate probe action")
        by_scene[key][action] = r
    if len(by_scene) != 15 or any(len(scene) != len(PROBE_ACTIONS) for scene in by_scene.values()):
        raise ValueError("Expected 45 unique probe outcomes")
    seeds = tuple(ct.SUPPORT_SEEDS)
    for draw in range(3):
        yield [tuple(by_scene[seed, item][a] for a in PROBE_ACTIONS)
               for i, item in enumerate(ITEMS)
               for j, seed in enumerate(seeds) if j != (draw + i) % 3]


def symmetric_slope(values):
    return float((values[-1] - values[0]) / (2 * AZIMUTH))


def fit_probes(source, archived, probes):
    weights = fit_archived(source, archived)
    w = weights["source"]
    diagnostics = []
    for draw, rows in enumerate(probe_draws(probes)):
        xs, actual = matrix_triplets(rows, local=False)
        xl, _ = matrix_triplets(rows, local=True)
        residual = actual - xs @ w
        local = ct.ridge(xl, residual, 8.)
        without = ablate_pose(xl, residual)
        weights[f"yaw_pose_{draw}"] = local
        weights[f"yaw_nopose_{draw}"] = without
        # Known synthetic pose-dependent slope, generated without outcomes.
        injected = np.array([ct.context_row(g[0])[1][2] * np.array([-AZIMUTH, 0., AZIMUTH])
                             for g in rows])
        injected_fit = (xl @ ct.ridge(xl, injected.ravel(), 8.)).reshape(-1, 3)
        slopes = []
        for i, scene in enumerate(rows):
            j = slice(3*i, 3*i+3)
            record = {
                "item": scene[0]["item"], "seed": scene[0]["seed"],
                "measured_reward_slope": symmetric_slope(actual[j]),
                "source_slope": symmetric_slope(xs[j] @ w),
                "measured_residual_slope": symmetric_slope(residual[j]),
                "fitted_residual_slope": symmetric_slope(xl[j] @ local),
                "ablation_residual_slope": symmetric_slope(xl[j] @ without),
                "injected_slope": symmetric_slope(injected[i]),
                "injected_fit_slope": symmetric_slope(injected_fit[i]),
                "reason": [r["reason"] for r in scene],
                "success": [r["success"] for r in scene],
                "collision": [r["collision"] for r in scene],
            }
            slopes.append(record)
        for k, item in enumerate(ITEMS):
            a, b = slopes[2*k:2*k+2]
            changes = {key: b[key] - a[key] for key in a if key.endswith("_slope")}
            wanted = changes["injected_slope"]
            diagnostics.append(dict(draw=draw, item=item, a=a, b=b, changes=changes,
                                    recovery_fraction=changes["injected_fit_slope"] / wanted if wanted else None))
    return weights, diagnostics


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
            rows.append(dict(continuous.evaluate(action), mode=name, split="fresh_repeated_azimuth"))
        discrete.reset(seed, True)
        decisions = {m: baseline.choose(discrete, m, models) for m in BASE_MODES}
        for choice in sorted(set(decisions.values())):
            discrete.reset(seed, True)
            list(discrete.run(baseline.GRIPS[choice]))
            rows.extend(dict(discrete.score, mode="v020_" + name, split="fresh_repeated_azimuth",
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
    if set(SEEDS).intersection(set(ct.SUPPORT_SEEDS) | set(ct.FRESH_SEEDS) | set(ct.TEST) | set(baseline.TRAIN) | set(range(5530100, 5530112)) | set(range(5540100, 5540112)) | set(range(5550100, 5550112))):
        raise ValueError("Benchmark fixture blocks overlap a previous split")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--support-out", required=True, type=Path)
    parser.add_argument("--diagnostics-out", required=True, type=Path)
    args = parser.parse_args()
    source, support = [json.loads((ct.OUT / f"{name}.json").read_text(encoding="utf-8"))
                       for name in ("source", "support")]
    for path in (args.out, args.support_out, args.diagnostics_out):
        path.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        probes = [row for batch in pool.map(collect_item, ITEMS) for row in batch]
    weights, diagnostics = fit_probes(source, support, probes)
    ct.write_json(args.support_out, probes)
    ct.write_json(args.diagnostics_out, diagnostics)
    jobs = [(i, SEEDS[j:j+3], weights) for i in ct.ITEMS for j in range(0, len(SEEDS), 3)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [record for batch in pool.map(evaluate, jobs) for record in batch]
    validate(rows, weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ct.write_json(args.out, rows)


if __name__ == "__main__":
    main()
