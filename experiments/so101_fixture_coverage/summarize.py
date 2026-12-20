"""Summarize fixed-family coverage comparisons; resample shared fixture blocks."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import fixture_coverage as cov


def summarize(rows):
    group_modes = tuple(f"{fit}_{family}_{i}" for fit in ("adapt", "scratch")
                        for family in cov.ASSIGNMENTS for i in range(3))
    cov.validate(rows, dict.fromkeys(group_modes))
    by_mode = {}
    for row in rows:
        by_mode.setdefault(row["mode"], {})[(row["seed"], row["item"])] = row
    matrices = {}
    collisions = {}
    for mode, seq in by_mode.items():
        ordered = [seq[seed, item] for seed in cov.SEEDS for item in cov.ITEMS]
        outcome = np.array([r["success"] for r in ordered], dtype=int).reshape(len(cov.SEEDS), -1)
        matrices[mode] = outcome
        collisions[mode] = np.array([r["collision"] for r in ordered], dtype=int).reshape(outcome.shape)
        print(mode, "success", int(outcome.sum()), "collision", int(collisions[mode].sum()),
              "reasons", dict(Counter(r["reason"] for r in ordered)),
              "item success", dict(zip(cov.ITEMS, outcome.sum(axis=0).tolist())))
    idx = np.random.default_rng(420).integers(0, len(cov.SEEDS), (10000, len(cov.SEEDS)))

    def summarize_change(delta):
        d = np.mean(delta, axis=1)
        bounds = np.quantile(100 * d[idx].mean(axis=1), [.025, .975]).tolist()
        return [round(float(100 * d.mean()), 2), *(round(x, 2) for x in bounds)]

    for fit in ("adapt", "scratch"):
        groups = {}
        for family in cov.ASSIGNMENTS:
            stack = np.stack([matrices[f"{fit}_{family}_{i}"] for i in range(3)])
            scores = stack.sum(axis=(1, 2))
            groups[family] = stack
            print("family", fit, family, scores.tolist(), "range", int(scores.max() - scores.min()))
        for i, (old, new) in enumerate(zip(groups["cluster"], groups["mixed"])):
            delta = new - old
            print("pair mixed vs cluster", fit, i, "rescue", int((delta == 1).sum()),
                  "regress", int((delta == -1).sum()), "delta and interval pp", summarize_change(delta))
        effect = (groups["mixed"] - groups["cluster"]).mean(axis=0)
        print("fixed-family mean mixed vs cluster", fit, "delta and interval pp", summarize_change(effect))
    for family in cov.ASSIGNMENTS:
        for i in range(3):
            a = matrices[f"adapt_{family}_{i}"] - matrices[f"scratch_{family}_{i}"]
            print("matched transfer vs scratch", family, i, "rescue", int((a == 1).sum()),
                  "regress", int((a == -1).sum()), "delta and interval pp", summarize_change(a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    path = args.file
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8") as stream:
        summarize(json.load(stream))
