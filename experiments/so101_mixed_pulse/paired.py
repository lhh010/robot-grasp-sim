"""Seed-block bootstrap for paired change versus zero force, pooled over two starts."""
import argparse
import random
from pathlib import Path

from robot_grasp.so101.mixed_pulse import CONDITIONS, MODES, SEEDS, analyze, key, p


def paired_deltas(rows):
    analyze(rows, "holdout")
    by = {key(row): row for row in rows}
    seeds = list(SEEDS["holdout"])
    rng = random.Random(570)
    draws = [rng.choices(seeds, k=len(seeds)) for _ in range(4000)]
    out = {}
    for mode in MODES:
        for dose in (15, 30, 45):
            levels = {}
            for label, metric in (("strict", lambda r: bool(r["strict"])),
                                  ("loss", lambda r: p.label(r)[0] is not None)):
                diffs = {}
                for seed in seeds:
                    ref = metric(by[seed, mode, 0, 0])
                    ds = [int(metric(by[seed, mode, d, t])) - int(ref)
                          for d, t in CONDITIONS if d == dose]
                    diffs[seed] = sum(ds) / len(ds)
                mean = sum(diffs.values()) / len(seeds)
                sims = sorted(sum(diffs[s] for s in draw) / len(seeds) for draw in draws)
                levels[label] = [round(x * 100, 2) for x in (mean, sims[100], sims[3899])]
            out[f"{mode}:{dose}"] = levels
    return out


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("files", nargs="+", type=Path)
    args.add_argument("--out", required=True, type=Path)
    arg = args.parse_args()
    p.r.ct.write_json(arg.out, paired_deltas([x for f in arg.files for x in p.w.read(f)]))
