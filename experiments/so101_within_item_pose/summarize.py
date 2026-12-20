"""Paired full-versus-ablated pose report, grouping by shared fixture seed."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
from robot_grasp.so101 import within_item_pose as exp


def summarize(rows):
    variants = [f"{fit}_{features}_{i}" for fit in ("transfer", "scratch")
                for features in ("pose", "nopose") for i in range(3)]
    variants += [f"transfer_mixed6_{i}" for i in range(3)]
    exp.validate(rows, dict.fromkeys(variants))
    by_mode = {}
    for row in rows:
        by_mode.setdefault(row["mode"], {})[(row["seed"], row["item"])] = row
    keys = [(seed, item) for seed in exp.SEEDS for item in exp.ITEMS]
    by_mode = {m: [seq[key] for key in keys] for m, seq in by_mode.items()}
    matrices = {}
    for mode, seq in by_mode.items():
        outcome = np.array([r["success"] for r in seq], dtype=int).reshape(len(exp.SEEDS), -1)
        matrices[mode] = outcome
        print(mode, "success", int(outcome.sum()), "collision", sum(r["collision"] for r in seq),
              "reasons", dict(Counter(r["reason"] for r in seq)),
              "item success", dict(zip(exp.ITEMS, outcome.sum(axis=0).tolist())))
    idx = np.random.default_rng(430).integers(0, len(exp.SEEDS), (10000, len(exp.SEEDS)))

    def effect(delta):
        per_seed = np.mean(delta, axis=1)
        bounds = np.quantile(100 * per_seed[idx].mean(axis=1), [.025, .975])
        return [round(float(x), 2) for x in [100 * per_seed.mean(), *bounds]]

    for fit in ("transfer", "scratch"):
        deltas = []
        for i in range(3):
            a, b = f"{fit}_pose_{i}", f"{fit}_nopose_{i}"
            gain = matrices[a] - matrices[b]
            deltas.append(gain)
            d = np.asarray([r["action"] for r in by_mode[a]]) - np.asarray([r["action"] for r in by_mode[b]])
            print("paired full vs no local pose", fit, i, "rescue", int((gain == 1).sum()),
                  "regress", int((gain == -1).sum()), "delta and interval pp", effect(gain),
                  "median absolute command deltas (deg, mm, N, N)",
                  np.round(np.median(abs(d), axis=0) * [20, 9, .12, .09], 4).tolist())
        print("fixed-draw mean full vs no local pose", fit,
              "delta and interval pp", effect(np.mean(deltas, axis=0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    path = parser.parse_args().file
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8") as stream:
        summarize(json.load(stream))
