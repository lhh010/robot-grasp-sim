"""Veto isolated bilateral impact after a delivered unloaded sample."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import burst_warning as w

SIZES = {"dev": w.SIZES["dev"], "holdout": ((36,37),(42,44),(48,49),(54,55),(57,58))}
SEEDS = {"dev": range(8481000,8481004), "holdout": range(8480100,8480112)}
MODES = (*w.MODES, "checked")


def jobs(split):
    return [(split,s,a,b,k,(135,145)[(i+j)%2]) for s in w.d.c.ARMS
            for i,(a,b) in enumerate(SIZES[split]) for j,k in enumerate(SEEDS[split])]


def checked(trace, keep, noise, end):
    previous_low = None
    for j, x in enumerate(trace):
        if x[0] + w.d.DELAY > end:
            break
        if not keep[j] or x[1] != "place":
            previous_low = None
            continue
        values = np.asarray(x[2:4]) + noise[j]
        if np.isfinite(values).all() and min(values) > 2:
            if previous_low != x[0] - w.d.STRIDE:
                return x[0] + w.d.DELAY + 1
        previous_low = x[0] if max(values) < .25 else None
    return None


def evaluate(row):
    case = w.evaluate(row)
    if case["group"] in ("reject","early"):
        return case
    r = row["runs"][0]
    info = r["intervention"]
    deadline = info["planned"]["place"]
    end = min(deadline, info["abort"]["step"]-1) if info["abort"] else deadline
    trace = r["telemetry"]["trace"]
    keep, noise, _ = w.d.n.v.channel(row["args"])
    for ms in (0, *w.BURSTS):
        hit = checked(trace, w.mask(trace,keep,deadline,ms), noise, end)
        times = case[str(ms)]
        lead = 2*(deadline+1-hit) if hit is not None else None
        times["checked"] = max((x for x in (lead,times["gap1"]) if x is not None), default=None)
        if not (times["gap1"] or 0) <= (times["checked"] or 0) <= (times["bilateral"] or 0):
            raise ValueError("unexpected order of lead times")
    return case


def summarize(root, expected):
    cases = []
    for path in sorted(root.rglob("*.xz")):
        rows = json.loads(lzma.decompress(path.read_bytes()))
        cases.extend(evaluate(row) for row in (rows if isinstance(rows,list) else [rows]))
    if sorted(tuple(x["args"]) for x in cases) != sorted(expected):
        raise ValueError("wrong cohort")
    seeds = sorted({x[4] for x in expected})
    ix = np.random.default_rng(848).integers(len(seeds), size=(10000,len(seeds)))
    groups = {}
    for group in ("failed","released","alarm","early","reject"):
        rows = [x for x in cases if x["group"] == group]
        stats = groups[group] = dict(n=len(rows))
        if group in ("early","reject"):
            continue
        for mode in MODES:
            def delta(x):
                return int(w.adverse(x,mode,w.BURSTS))-int(w.adverse(x,"bilateral",w.BURSTS))
            counts = np.array([sum(delta(x) for x in rows if x["args"][4]==k) for k in seeds])
            stats[mode] = dict(original=sum(w.adverse(x,mode,[0]) for x in rows),
                               stress=sum(w.adverse(x,mode,w.BURSTS) for x in rows),
                               interval=np.quantile(counts[ix].sum(1),[.025,.975]).tolist())
        stats["changed"] = [x["args"] for x in rows if delta(x)]
    return dict(groups=groups, cases=cases, actual=sum(x["actual"] for x in cases))


if __name__ == "__main__":
    history = {"alpha28": (w.d.ROOT/"holdout",w.d.jobs("holdout")),
               "alpha29": (Path("experiments/bounded_gap/holdout"),w.b.jobs("holdout")),
               "alpha30": (Path("experiments/burst_warning/holdout"),w.jobs("holdout"))}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=(*SIZES,*history), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--read", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.split in history:
        root, expected = history[args.split]
    else:
        root, expected = args.read or args.out, jobs(args.split)
        if not args.read:
            with ProcessPoolExecutor(args.workers) as pool:
                list(pool.map(w.collect, [(root/f"{i:03}.xz",job) for i,job in enumerate(expected)]))
    w.d.f.live.m.write(args.out/"summary.json", summarize(root,expected))
