"""Causal closure and load observations on unchanged SO-101 placements."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import placement_closure_chronology as c

ROOT = Path("experiments/contact_closure")
SIZES = {"dev": ((39,40),(52,53)),
         "holdout": ((36,38),(43,44),(49,50),(54,56),(58,59),(60,59))}
SEEDS = {"dev": range(8861000,8861004), "holdout": range(8860100,8860112)}
MODES = ("closure", "low", "joint", "confirm")


def jobs(split):
    return [(split,s,w,h,k,m) for s in c.d.c.ARMS for w,h in SIZES[split]
            for k in SEEDS[split] for m in c.d.MASSES]


def first_hits(packets, ref):
    hits = dict.fromkeys(MODES)
    prev = None
    for p in packets:
        closed = ref is not None and ref - p["opening_mm"] >= 3
        low = max(p["force_N"]) < .25
        joint = closed and low
        confirmed = joint and prev is not None and 0 < p["source"] - prev <= 2*c.d.STRIDE
        for mode, ok in zip(MODES, (closed, low, joint, confirmed)):
            if ok and hits[mode] is None:
                hits[mode] = p["usable"]
        prev = p["source"] if joint else None
    return hits


def score(row):
    x = c.score(row)
    if "lanes" not in x:
        return x
    info = row["runs"][0]["intervention"]
    deadline = info["planned"]["place"]
    x["abort_lead"] = 2*(deadline+1-info["abort"]["step"]) if info["abort"] else None
    for key, lane in x["lanes"].items():
        source = lane["reference_fallback"]
        ref = None if source == "missing" else lane[source]["ref_mm"]
        hits = first_hits(lane["place"],ref)
        leads = {k:2*(deadline+1-t) if t is not None else None for k,t in hits.items()}
        if leads["closure"] != lane["fallback_levels"]["3"].get("lead_ms"):
            raise ValueError("alpha.35 closure parity")
        x["lanes"][key] = dict(ref=source, base=lane["existing_lead_ms"], **leads)
    return x


def metric(x, lane, mode):
    a = x["lanes"][lane]
    hit, base = a[mode], a["base"]
    earlier = hit is not None and (base is None or hit > base)
    if x["group"] == "failed":
        return earlier and hit - (base or 0) >= 60
    if x["group"] == "alarm":
        return earlier and hit > x["abort_lead"]
    return earlier


def group_report(rows, lanes, group, seeds, ix):
    reduce = all if group == "failed" else any
    counts = {}
    result = dict(n=len(rows))
    for mode in MODES:
        keys = [x["args"] for x in rows if reduce(metric(x,l,mode) for l in lanes)]
        counts[mode] = np.array([sum(a[4]==k for a in keys) for k in seeds])
        diff = counts[mode] - counts["closure"]
        result[mode] = dict(n=len(keys), delta95=np.quantile(diff[ix].sum(1),[.025,.975]).tolist())
        if group == "released":
            result[mode]["new"] = sum(any(x["lanes"][l]["base"] is None and
                                          x["lanes"][l][mode] is not None for l in lanes) for x in rows)
    if group == "failed":
        for mode in ("base",*MODES):
            result.setdefault(mode,{})["short"] = sum(any(
                max(x["lanes"][l][mode] or 0,x["lanes"][l]["base"] or 0)<60 for l in lanes) for x in rows)
    return result


def summarize(rows, expected):
    if sorted(tuple(x["args"]) for x in rows) != sorted(expected):
        raise ValueError("cohort mismatch")
    cases = [score(row) for row in rows]
    seeds = sorted({a[4] for a in expected})
    ix = np.random.default_rng(886).integers(len(seeds),size=(10000,len(seeds)))
    result = dict(actual=sum(x["actual"] for x in cases),
                  groups=Counter(x["group"] for x in cases),
                  boundary=Counter(x["group"] for x in cases if x["args"][2]==60),
                  references={l:Counter(x["lanes"][l]["ref"] for x in cases if "lanes" in x)
                              for l in c.LANES})
    for key, lanes in (("original",("0",)), ("stress",c.LANES[1:])):
        result[key] = {g:group_report([x for x in cases if x["group"]==g],lanes,g,seeds,ix)
                       for g in ("failed","released","alarm")}
    return dict(**result,cases=cases)


def collect(task):
    path, args = task
    rows = [c.d.simulate(job) for job in args]
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(c.d.c.canonical(rows),preset=3))
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=(*SIZES,"history"),required=True)
    p.add_argument("--out", type=Path,required=True)
    p.add_argument("--read", type=Path)
    p.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.split == "history":
        expected = c.jobs("holdout")
        root = c.ROOT/"holdout"
    else:
        expected = jobs(a.split)
        root = a.read or a.out
        if not a.read:
            tasks = [(root/f"{i:03}.xz",expected[i:i+4]) for i in range(0,len(expected),4)]
            with ProcessPoolExecutor(a.workers) as pool:
                list(pool.map(collect,tasks))
    c.d.f.live.m.write(a.out/"summary.json",summarize(c.read(root),expected))
