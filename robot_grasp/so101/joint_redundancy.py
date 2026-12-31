"""Replay bounded packet redundancy at the true time of first receipt."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import early_joint_load as e

j = e.j
ROOT = Path("experiments/joint_redundancy")
SEEDS = {"dev":range(9221000,9221004), "holdout":range(9220100,9220112)}
OBJECTS = {"dev":(("box",37,41), ("box",46,51), ("cylinder",43,48)),
           "holdout":(("box",34,39), ("box",44,49), ("box",51,56),
                      ("cylinder",39,44), ("cylinder",48,53))}
TIMES, STREAMS = e.TIMES, e.STREAMS
DEPTHS = (1, 3, 6)


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in j.old.MASSES for mu in j.old.SURFACES[split]]


def source(row, stream):
    # Use the archived channel's exact random draw order, including burst lengths.
    _, shape, w, h, seed, _, _ = row["args"]
    rng = np.random.default_rng([9200,seed,w,h,int(shape=="box")])
    n = 500
    keep = rng.random(n) >= .25
    for i in range(n):
        if rng.random()<.04:
            keep[i:i+int(rng.integers(3,7))] = False
    factor = 2 if stream in ("stress","drift") else 1
    noise = factor*(rng.normal(0.,.012,(n,5))+rng.normal(0.,.008,5))
    rate = np.clip(rng.normal(0.,.0015,5),-.003,.003) if stream=="drift" else np.zeros(5)
    sigma = .15*factor
    if stream == "ideal":
        keep[:] = True
        noise[:] = 0.
        sigma = 0.
    sensor = np.random.default_rng([9210,seed,w,h,int(shape=="box")])
    perturb = sensor.normal(0.,sigma,n)
    trace, samples = row["trace"], {}
    lower = row["plan"]["lower"]
    for i, (step,phase,_,_,height,loaded,empty,jac) in enumerate(trace):
        if step != 10*i+1:
            raise ValueError("changed source grid")
        if i<2 or phase not in ("lower","lift") or np.max(np.abs([loaded,empty])) >= 2.94-1e-6:
            continue
        reference = phase=="lower" and lower-500<step<=lower
        if reference and stream=="missing":
            continue
        tau = np.subtract(loaded,empty)+noise[i]+rate*(step-1)*.002
        if reference and stream=="contaminated":
            tau[1] += .15
        accel = (height-2*trace[i-1][4]+trace[i-2][4])/.02**2+perturb[i]
        samples[i] = (step,phase,tau,np.asarray(jac),accel)
    return samples, keep[:len(trace)]


def recover(samples, keep, depth, deadline):
    seen = {}
    sent = 0
    for i, ok in enumerate(keep):
        frame = 10*i+1
        if frame <= deadline:
            sent += min(i+1, depth)
        arrival = frame+21
        if not ok or arrival>deadline+1:
            continue
        for k in range(max(0,i-depth+1), i+1):
            if k in samples:
                seen.setdefault(k, arrival)
    return [samples[k] for k in sorted(seen)], seen, sent


def evaluate(row, stream):
    if row.get("gate") != "admitted":
        return {str(depth):{str(ms):{"reason":"reject"} for ms in TIMES} for depth in DEPTHS}
    samples, keep = source(row,stream)
    baseline = e.evaluate(row,stream)
    plan = row["plan"]
    cutoff = min(v for v in (row["abort"],row["early_open"],plan["lift"]) if v is not None)
    result = {}
    for depth in DEPTHS:
        by_time = result[str(depth)] = {}
        for ms in TIMES:
            end = plan["close"]+ms//2
            data, arrivals, sent = recover(samples,keep,depth,end)
            z = e.score(data,plan,end) if end+1 < cutoff else {"reason":"stopped"}
            if depth==1 and z != baseline[str(ms)]:
                raise ValueError("single-frame replay mismatch")
            latest = z.pop("latest", None)
            if latest is not None:
                z["latest"] = arrivals[(latest-22)//10]
            z.update(sent=sent, recovered=sum(v>10*k+22 for k,v in arrivals.items()))
            by_time[str(ms)] = z
    return result


def summarize(cases, stream, depth, ms):
    obs = [(x["args"][-2], x[stream][str(depth)][str(ms)]) for x in cases]
    light = [(m, z["upper"]) for m,z in obs if z.get("upper") is not None and z["upper"]<.145]
    return dict(light=sum(m==135 for m,v in light), heavy_as_light=sum(m==155 for m,v in light),
                missing=sum(z.get("upper") is None for _,z in obs),
                reasons=Counter(z["reason"] for _,z in obs),
                sent=sum(z.get("sent",0) for _,z in obs))


def analyze(rows, split):
    if [tuple(r["args"]) for r in rows] != jobs(split):
        raise ValueError("cohort drift")
    for left, right in zip(rows[::2],rows[1::2],strict=True):
        if any(left.get(k)!=right.get(k) for k in ("status","frames","candidate","gate","path_hash")):
            raise ValueError("surface changed plan")
    cases = [dict(args=r["args"], **{s:evaluate(r,s) for s in STREAMS}) for r in rows]
    totals = {s:{str(depth):{str(ms):summarize(cases,s,depth,ms) for ms in TIMES}
                 for depth in DEPTHS} for s in STREAMS}
    physics = {k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
               for k in ("success","strict","alarm","collision","high","released")}
    result = dict(cases=cases, totals=totals, physics=physics, n=len(rows))
    result["passed"] = e.gate(dict(physics=physics,n=len(rows),totals={
        s:{"240":{"upper":z["6"]["240"]}} for s,z in totals.items()}))
    if split=="holdout":
        idx = np.random.default_rng(922).integers(12, size=(10000,12))
        for stream in ("nominal","stress","drift"):
            for depth in DEPTHS:
                counts = np.array([summarize([r for r in cases if r["args"][4]==k],stream,depth,240)["light"]
                                   for k in SEEDS[split]])
                if depth==1:
                    baseline = counts
                z = totals[stream][str(depth)]["240"]
                for key, data in (("coverage",counts),("vs_single",counts-baseline)):
                    z[key+"_interval"] = np.quantile(data[idx].sum(axis=1),[.025,.975]).tolist()
    return result
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke","collect","verify"))
    parser.add_argument("--split", choices=tuple(SEEDS), default="dev")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    opt = parser.parse_args()
    root, split = opt.root, opt.split
    if opt.action == "smoke":
        row = j.simulate(("dev","box",37,41,9229001,135,1.), True)
        root.mkdir(parents=True, exist_ok=True)
        j.old.dump(root/"smoke.json", {k:row[k] for k in ("args","parity","trajectory","outcome")})
        print("control parity", row["parity"])
        return
    if split == "holdout" and not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    out = root/split
    if opt.action == "collect":
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("use a new output folder")
        cohort = jobs(split)
        tasks = [(out/f"{i:03}.xz",cohort[i:i+2]) for i in range(0,len(cohort),2)]
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(j.collect,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    summary = analyze(rows, split)
    if opt.action == "verify":
        if summary != json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        j.old.dump(out/"summary.json", summary)
    print(summary["physics"], "passed", summary["passed"])


if __name__ == "__main__":
    main()
