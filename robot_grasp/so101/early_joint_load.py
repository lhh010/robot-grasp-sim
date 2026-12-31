"""Early unsaturated torque samples with causal wrist acceleration correction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import joint_load as j

ROOT = Path("experiments/early_joint_load")
SEEDS = {"dev":range(9211000,9211004), "holdout":range(9210100,9210112)}
OBJECTS = {"dev":(("box",35,40), ("box",47,51), ("cylinder",44,48)),
           "holdout":(("box",33,37), ("box",42,47), ("box",52,55),
                      ("cylinder",40,44), ("cylinder",49,53))}
TIMES = (160, 200, 240)
RULES = ("static", "corrected", "upper")
STREAMS = j.STREAMS


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in j.old.MASSES for mu in j.old.SURFACES[split]]


def delivered(row, stream):
    _, shape, w, h, seed, _, _ = row["args"]
    rng = np.random.default_rng([9210, seed, w, h, int(shape=="box")])
    sigma = .30 if stream in ("stress","drift") else .15
    noise = rng.normal(0., sigma if stream!="ideal" else 0., 500)
    trace = row["trace"]
    out = []
    for step, phase, tau, jac in j.packets(row, stream):
        i = (step-1)//10
        if i<2 or phase not in ("lower","lift"):
            continue
        if np.max(np.abs(trace[i][5:7])) >= 2.94-1e-6:
            continue
        accel = (trace[i][4]-2*trace[i-1][4]+trace[i-2][4])/.02**2 + noise[i]
        out.append((step,phase,tau,jac,accel))
    return out


def score(samples, plan, deadline):
    p = [x for x in samples if x[0]+21 <= deadline+1]
    ref = [x[2] for x in p if x[1]=="lower" and plan["lower"]-500 < x[0] <= plan["lower"]]
    lift = [x for x in p if x[1]=="lift" and 20 <= x[0]-plan["close"] <= 100
            and x[3]@x[3] >= .15**2 and abs(x[4]) <= 2.]
    r = dict(n=len(lift), ref_n=len(ref), latest=lift[-1][0]+21 if lift else None,
             static=None, corrected=None, upper=None)
    if len(ref)<16:
        return dict(r, reason="missing_reference")
    bias = np.median(ref, axis=0)
    if np.max(np.abs(bias)) > .08:
        return dict(r, reason="contamination")
    if len(lift)<3:
        return dict(r, reason="missing_load")
    raw = np.array([j.apparent(x[2]-bias, x[3]) for x in lift])
    corrected = raw*9.81/(9.81+np.array([x[4] for x in lift]))
    if not np.isfinite(corrected).all():
        raise ValueError("invalid estimate")
    return dict(r, reason="valid", static=float(np.median(raw)),
                corrected=float(np.median(corrected)), upper=float(j.conservative(corrected)))


def evaluate(row, stream):
    if row.get("gate") != "admitted":
        return {str(ms):{"reason":"reject"} for ms in TIMES}
    p = delivered(row,stream)
    plan = row["plan"]
    stop = min(v for v in (row["abort"],row["early_open"],plan["lift"]) if v is not None)
    return {str(ms):score(p, plan, plan["close"]+ms//2)
            if plan["close"]+ms//2+1<stop else {"reason":"stopped"} for ms in TIMES}


def gate(report):
    if report["physics"]["strict"] != report["n"]:
        return False
    for stream in ("nominal", "stress", "drift", "missing", "contaminated"):
        z = report["totals"][stream]["240"]["upper"]
        if stream in ("missing", "contaminated"):
            if z["missing"] != report["n"]:
                return False
        elif z["heavy_as_light"] or z["light"] < report["n"]/(8 if stream == "drift" else 4):
            return False
    return True


def analyze(rows, split):
    if [tuple(r["args"]) for r in rows] != jobs(split):
        raise ValueError("cohort drift")
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        if any(left.get(k)!=right.get(k) for k in ("status","frames","candidate","gate","path_hash")):
            raise ValueError("surface changed plan")
    cases = [dict(args=r["args"], **{s:evaluate(r,s) for s in STREAMS}) for r in rows]
    totals = {s:{str(ms):{rule:j.stats(cases,s,ms,rule) for rule in RULES} for ms in TIMES} for s in STREAMS}
    physics = {k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
               for k in ("success","strict","alarm","collision","high","released")}
    result = dict(cases=cases, totals=totals, physics=physics, n=len(rows))
    result["passed"] = gate(result)
    if split == "holdout":
        indices = np.random.default_rng(921).integers(12, size=(10000,12))
        for stream in ("nominal","stress","drift"):
            by_seed = np.array([j.stats([x for x in cases if x["args"][4]==k],stream,240,"upper")["light"]
                                for k in SEEDS[split]])
            totals[stream]["240"]["upper"]["light_interval"] = np.quantile(
                by_seed[indices].sum(axis=1), [.025,.975]).tolist()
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
        row = j.simulate(("dev","box",35,40,9219001,135,1.), True)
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
