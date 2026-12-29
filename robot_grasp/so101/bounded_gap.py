"""Bounded source age across missing placement samples, without actuation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import dual_packet_evidence as d

SIZES = {"dev":((39,38),(51,52)), "holdout":((36,34),(42,43),(47,48),(53,54),(57,58))}
SEEDS = {"dev":range(8461000,8461004),"holdout":range(8460100,8460112)}
MODES = ("adjacent","gap1","gap2")


def detect(trace,keep,noise,end,missing):
    if missing not in (0,1,2):
        raise ValueError("invalid missing budget")
    first = None
    for j,x in enumerate(trace):
        source = x[0]
        if source+d.DELAY>end:
            break
        if x[1]!="place":
            first = None
            continue
        if first is not None and source-first>(missing+1)*d.STRIDE:
            first = None
        if not keep[j]:
            continue
        values = np.maximum(0.,np.asarray(x[2:4])+noise[j])
        if not np.isfinite(values).all() or max(values)<=2:
            first = None
        elif first is not None:
            usable = source+d.DELAY+1
            return dict(first=first,last=source,usable=usable,age_ms=2*(usable-first))
        else:
            first = source
    return None


def score(row):
    ref = d.verify(row)
    out = dict(args=row["args"],group=ref["group"],actual=ref["actual"])
    if ref["group"] in ("reject","early"):
        return out
    r = row["runs"][0]
    info = r["intervention"]
    end = deadline = info["planned"]["place"]
    if info["abort"]:
        end = min(end,info["abort"]["step"]-1)
    trace = r["telemetry"]["trace"]
    keep,noise,_ = d.n.v.channel(row["args"])
    previous = None
    for budget,key in enumerate(MODES):
        hit = detect(trace,keep,noise,end,budget)
        if hit:
            hit["lead_ms"] = 2*(deadline+1-hit["usable"])
        if previous and (not hit or hit["usable"]>previous["usable"]):
            raise ValueError("nonmonotone relaxation")
        if not budget:
            pair = ref["pair"]
            if bool(pair)!=bool(hit) or (hit and (hit["first"],hit["last"],hit["lead_ms"])!=(
                    pair["first"]["source"],pair["second"]["source"],ref["lead_ms"])):
                raise ValueError("alpha.28 baseline drift")
        out[key] = hit
        previous = hit
    return out


def jobs(split):
    return [(split,s,w,h,k,m) for s in d.c.ARMS for w,h in SIZES[split]
            for k in SEEDS[split] for m in d.MASSES]


def collect(job):
    path,args = job
    rows = [d.simulate(x) for x in args]
    for row in rows:
        score(row)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(d.c.canonical(rows),preset=3))
    tmp.replace(path)


def summarize(root,split):
    history = split=="history"
    expected = d.jobs("holdout") if history else jobs(split)
    seeds = d.SEEDS["holdout"] if history else SEEDS[split]
    files = sorted(root.glob("*/*.xz" if history else "*.xz"))
    records = [score(x) for p in files for x in json.loads(lzma.decompress(p.read_bytes()))]
    if sorted(tuple(x["args"]) for x in records)!=sorted(expected):
        raise ValueError("wrong cohort")
    groups = {}
    ix = np.random.default_rng(846).integers(len(seeds),size=(10000,len(seeds)))
    for group in ("failed","released","alarm","reject","early"):
        subset = [x for x in records if x["group"]==group]
        stats = dict(n=len(subset))
        for key in MODES:
            hits = [x[key] for x in subset if x.get(key)]
            lead = [x["lead_ms"] for x in hits]
            stats[key] = dict(hits=len(hits),short=sum(t<60 for t in lead),
                              min_ms=min(lead,default=None),median_ms=float(np.median(lead)) if hits else None)
            if group in ("failed","released","alarm"):
                def good(x,k):
                    return int(bool(x[k]) and (group!="failed" or x[k]["lead_ms"]>=60))
                delta = np.array([sum(good(x,key)-good(x,"adjacent") for x in subset if x["args"][4]==s)
                                  for s in seeds])
                stats[key].update(delta=int(delta.sum()),interval=np.quantile(delta[ix].sum(1),[.025,.975]).tolist())
        groups[group] = stats
    return dict(groups=groups,actual=sum(x["actual"] for x in records),cases=records)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=(*SIZES,"history"),required=True)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    source = opt.read
    if opt.split=="history":
        source = d.ROOT/"holdout"
    if source is None:
        source = opt.out
        cohort = jobs(opt.split)
        todo = [(source/f"{i:03}.xz",cohort[i:i+4]) for i in range(0,len(cohort),4)]
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(collect,[task for task in todo if not task[0].exists()]))
    d.f.live.m.write(opt.out/"summary.json",summarize(source,opt.split))
