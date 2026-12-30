"""Independent paired replication of one-packet closure and low load."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot_grasp.so101 import contact_closure as a

SIZES = {"dev": ((38,39),(51,53)),
         "holdout": ((35,37),(44,45),(50,52),(55,56),(59,59))}
SEEDS = {"dev": range(8881000,8881004), "holdout": range(8880100,8880112)}
LANES = {"original": ("0",), "stress": a.c.LANES[1:]}


def jobs(split):
    return [(split,s,w,h,k,m) for s in a.c.d.c.ARMS for w,h in SIZES[split]
            for k in SEEDS[split] for m in a.c.d.MASSES]


def outcome(x, mode, lanes):
    failed = x["group"] == "failed"
    flag = (all if failed else any)(a.metric(x,l,mode) for l in lanes)
    short = failed and any(max(x["lanes"][l]["base"] or 0,
                               x["lanes"][l][mode] or 0)<60 for l in lanes)
    return flag, short


def paired(rows, group, lanes, seeds, ix):
    records = [x for x in rows if x["group"]==group]
    out = dict(n=len(records))
    for mode in ("joint","confirm"):
        lost, gained, short_added, short_removed = [], [], [], []
        for x in records:
            old, late = outcome(x,"closure",lanes)
            new, delayed = outcome(x,mode,lanes)
            key = x["args"]
            if old and not new:
                lost.append(key)
            if new and not old:
                gained.append(key)
            if delayed and not late:
                short_added.append(key)
            if late and not delayed:
                short_removed.append(key)
        weights = Counter(x[4] for x in gained)
        weights.subtract(x[4] for x in lost)
        diff = np.array([weights[k] for k in seeds])
        out[mode] = dict(closure_only=lost,candidate_only=gained,
                         short_added=short_added,short_removed=short_removed,
                         delta95=np.quantile(diff[ix].sum(1),[.025,.975]).tolist())
    return out


def summarize(rows, expected):
    result = a.summarize(rows,expected)
    seeds = sorted({x[4] for x in expected})
    ix = np.random.default_rng(888).integers(len(seeds),size=(10000,len(seeds)))
    cases = result["cases"]
    reports = {}
    for k, lanes in LANES.items():
        for g in ("failed","released","alarm"):
            for mode in a.MODES:
                # Remove the inherited bootstrap, replaced below for primary contrasts.
                result[k][g][mode].pop("delta95")
        reports[k] = {g:paired(cases,g,lanes,seeds,ix) for g in ("failed","released","alarm")}
    strata = {}
    for s in a.c.d.c.ARMS:
        for m in a.c.d.MASSES:
            subset = [x for x in cases if x["args"][1]==s and x["args"][-1]==m]
            strata[f"{s}_{m}"] = dict(groups=Counter(x["group"] for x in subset),
                stress={g:{mode:sum(outcome(x,mode,LANES["stress"])[0]
                                    for x in subset if x["group"]==g)
                           for mode in ("closure","joint","confirm")}
                        for g in ("failed","released","alarm")})
    return dict(**result,paired=reports,strata=strata,
                boundary59=Counter(x["group"] for x in cases if x["args"][2]==59))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=(*SIZES,"history"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=4)
    opt = p.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    if opt.split=="history":
        expected, root = a.jobs("holdout"), a.ROOT/"holdout"
    else:
        expected, root = jobs(opt.split), opt.read or opt.out
        if not opt.read:
            tasks = [(root/f"{i:03}.xz",expected[i:i+4]) for i in range(0,len(expected),4)]
            with ProcessPoolExecutor(opt.workers) as pool:
                list(pool.map(a.collect,tasks))
    a.c.d.f.live.m.write(opt.out/"summary.json",summarize(a.c.read(root),expected))
