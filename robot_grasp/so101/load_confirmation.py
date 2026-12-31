"""Require agreement across pre-contact and lift evidence. No action selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import table_scale as t, common_bias as g

ROOT = Path("experiments/load_confirmation")
SEEDS = {"dev":range(9301000,9301004), "holdout":range(9300100,9300112)}
OBJECTS = {"dev":(("box",37,45), ("box",49,55), ("cylinder",46,53)),
           "holdout":(("box",34,42), ("box",45,52), ("box",54,60),
                      ("cylinder",42,49), ("cylinder",51,58))}
SCENARIOS = {
    "nominal": ("nominal","nominal"), "stress": ("stress","stress"),
    "drift": ("drift","drift"), "table_low": ("partial","stress"),
    "arm_drift": ("stress","shared_drift"), "arm_step": ("stress","post12"),
    "both_drift": ("partial","shared_drift"), "both_step": ("partial","post12"),
    "bad_table": ("bad_cal","nominal"), "bad_arm": ("nominal","missing"),
}
REQUIRED = ("nominal","stress","drift","table_low","arm_drift","arm_step")
MODES = ("table","arm","confirmed")


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in t.j.old.MASSES for mu in t.j.old.SURFACES[split]]


def confirm(table, arm):
    if table is None or arm is None:
        return None
    return table and arm


def evaluate(row, model):
    tables, arms = {}, {}
    result = dict(args=row["args"])
    for scenario,(left,right) in SCENARIOS.items():
        if left not in tables:
            tables[left] = (t.decide(*t.sample(row,left),row["plan"]["approach"])
                            if row.get("gate")=="admitted" else dict(light=None,reason="reject"))
        if right not in arms:
            arms[right] = g.evaluate(row,right,model)
        x,y = tables[left]["light"],arms[right]["learned"]
        result[scenario] = dict(table=x, arm=y, confirmed=confirm(x,y))
    result.update(tables=tables,arms=arms)
    return result


def gate(n, physics, totals):
    if physics["strict"]!=n:
        return False
    for s in REQUIRED:
        z = totals[s]["confirmed"]
        if z["heavy_as_light"] or z["light"] < n/(4 if s in ("nominal","stress") else 8):
            return False
    return all(totals[s]["confirmed"]["missing"]==n for s in ("bad_table","bad_arm"))


def analyze(rows,split):
    if [tuple(x["args"]) for x in rows] != jobs(split):
        raise ValueError("wrong cohort")
    for x,y in zip(rows[::2],rows[1::2],strict=True):
        if any(x.get(k)!=y.get(k) for k in ("status","frames","candidate","gate","path_hash")):
            raise ValueError("unpaired surface")
    model = g.model()
    cases = [evaluate(row,model) for row in rows]
    physics = {k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
               for k in ("success","strict","alarm","collision","high","released")}
    totals = {}
    draws = np.random.default_rng(930).integers(12,size=(10000,12))
    for s in SCENARIOS:
        z = totals[s] = {m:t.counts([(x["args"][-2],x[s][m]) for x in cases]) for m in MODES}
        z["blocked"] = z["table"]["heavy_as_light"]-z["confirmed"]["heavy_as_light"]
        if split=="holdout":
            blocks = np.array([sum(int(x[s]["confirmed"] is True)-int(x[s]["table"] is True)
                                   for x in cases if x["args"][4]==seed and x["args"][-2]==135)
                               for seed in SEEDS[split]])
            z["delta_interval"] = np.quantile(blocks[draws].sum(1),[.025,.975]).tolist()
    return dict(cases=cases, totals=totals, physics=physics, passed=gate(len(cases),physics,totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke","collect","verify"))
    parser.add_argument("--split", choices=tuple(SEEDS), default="dev")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    opt = parser.parse_args()
    root, split = opt.root, opt.split
    if opt.action == "smoke":
        row = t.simulate(("dev","box",37,45,9309000,135,1.), True)
        root.mkdir(parents=True, exist_ok=True)
        t.j.old.dump(root/"smoke.json", {k:row[k] for k in ("args","parity","trajectory","outcome")})
        print("control parity", row["parity"], "standard", t.standard())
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
            list(pool.map(t.collect,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    summary = analyze(rows, split)
    if opt.action == "verify":
        if summary != json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        t.j.old.dump(out/"summary.json", summary)
    print(summary["physics"], "passed", summary["passed"])


if __name__ == "__main__":
    main()
