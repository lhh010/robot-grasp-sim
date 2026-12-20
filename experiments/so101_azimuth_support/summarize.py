"""Paired full-versus-ablated pose report, grouping by shared fixture seed."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
from robot_grasp.so101 import azimuth_support as exp


def summarize(rows):
    variants = [f"yaw_{kind}_{i}" for kind in ("pose", "nopose") for i in range(3)]
    variants += [f"archived_pose_{i}" for i in range(3)]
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
    idx = np.random.default_rng(440).integers(0, len(exp.SEEDS), (10000, len(exp.SEEDS)))

    def effect(delta):
        per_seed = np.mean(delta, axis=1)
        bounds = np.quantile(100 * per_seed[idx].mean(axis=1), [.025, .975])
        return [round(float(x), 2) for x in [100 * per_seed.mean(), *bounds]]

    deltas = []
    for i in range(3):
        a, b = f"yaw_pose_{i}", f"yaw_nopose_{i}"
        gain = matrices[a] - matrices[b]
        deltas.append(gain)
        d = np.asarray([r["action"] for r in by_mode[a]]) - np.asarray([r["action"] for r in by_mode[b]])
        print("paired full vs no local pose", i, "rescue", int((gain == 1).sum()),
              "regress", int((gain == -1).sum()), "delta and interval pp", effect(gain),
              "median absolute command deltas (deg, mm, N, N)",
              np.round(np.median(abs(d), axis=0) * [20, 9, .12, .09], 4).tolist())
        g = matrices[a] - matrices[f"archived_pose_{i}"]
        print("new support vs old triplets (different actions)", i, "rescue", int((g == 1).sum()),
              "regress", int((g == -1).sum()), "delta and interval pp", effect(g))
    print("fixed-draw mean full vs no local pose", "delta and interval pp", effect(np.mean(deltas, axis=0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    path = parser.parse_args().file
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8") as stream:
        summarize(json.load(stream))
