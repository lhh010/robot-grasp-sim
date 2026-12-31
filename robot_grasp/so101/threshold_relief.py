"""Check the frozen closed-loop policy at and around its mass threshold."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import online_relief as r

ROOT = Path("experiments/threshold_relief")
SEEDS = {"dev":range(9351000,9351002), "holdout":range(9350100,9350108)}
OBJECTS = {"dev":(("box",37,45), ("cylinder",45,51)),
           "holdout":(("box",35,42), ("box",50,59), ("cylinder",46,54))}
MASSES = (135,140,145,150,155)


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in MASSES for mu in r.j.old.SURFACES[split]]


def summarize(cases):
    z = r.group(cases)
    # The original two-point report calls everything other than 155 g light.
    del z["light_steps"],z["heavy_steps"]
    z["safe_side"] = sum(x["changed"] and x["args"][-2]<145 for x in cases)
    z["at_or_above"] = sum(x["changed"] and x["args"][-2]>=145 for x in cases)
    decisions = [x["decision"] for x in cases if "decision" in x]
    z["arm"] = sum(x["arm"] is True for x in decisions)
    z["table"] = sum(x["table"]["light"] is True for x in decisions)
    z["missing"] = len(cases)-sum(x["light"] is not None for x in decisions)
    return z


def gate(z,masses):
    return (all(z[m]["strict"]==z["n"] and z[m]["released"]==z["n"] and
                not any(z[m][k] for k in ("alarm","high","collision")) for m in r.MODES)
            and not z["at_or_above"] and masses["135"]["safe_side"]>=masses["135"]["n"]/2
            and masses["140"]["safe_side"]>0 and z["delta"] is not None and z["delta"]<=-.5
            and z.get("interval",[-1])[-1]<0)


def analyze(rows,split):
    if [tuple(x["args"]) for x in rows]!=jobs(split):
        raise ValueError("cohort drift")
    block = 2*len(MASSES)
    if any(x["meta"]!=y["meta"] for x,y in zip(rows[::2],rows[1::2],strict=True)):
        raise ValueError("surface matching failed")
    shifts = {f:sum(any(y["meta"][f]!=rows[i]["meta"][f] for y in rows[i+2:i+block:2])
                    for i in range(0,len(rows),block)) for f in ("frames","path","gate")}
    shifts["groups"] = len(rows)//block
    cases = [r.check(x) for x in rows]
    z = summarize(cases)
    masses = {str(m):summarize([x for x in cases if x["args"][-2]==m]) for m in MASSES}
    groups = {f"{s}_{w}_{h}_{m}":summarize([x for x in cases if tuple(x["args"][1:4])==(s,w,h)
                                           and x["args"][-2]==m])
              for s,w,h in OBJECTS[split] for m in MASSES}
    if split=="holdout" and z["common"]:
        totals = np.array([[sum(x[m]["impulse"] for x in cases if x["args"][4]==k
                                and all(x.get(n,{}).get("strict") for n in r.MODES))
                            for m in r.MODES] for k in SEEDS[split]])
        draws = np.random.default_rng(935).integers(len(totals),size=(10000,len(totals)))
        ref,act = totals[draws].sum(1).T
        ok = ref>0
        z["interval"] = np.quantile(100*(act[ok]/ref[ok]-1),[.025,.975]).tolist()
    return dict(cases=cases,shifts=shifts,totals=z,groups=groups,masses=masses,passed=gate(z,masses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke","collect","verify"))
    parser.add_argument("--split", choices=tuple(SEEDS), default="dev")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    opt = parser.parse_args()
    root, split = opt.root, opt.split
    if opt.action == "smoke":
        row = r.simulate(("dev","box",37,45,9359000,135,1.), True)
        root.mkdir(parents=True, exist_ok=True)
        r.j.old.dump(root/"smoke.json", {k:row[k] for k in ("args","parity","meta")})
        print("control parity", row["parity"], "step", r.check(row)["changed"])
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
            list(pool.map(r.collect,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    summary = analyze(rows, split)
    if opt.action == "verify":
        if summary != json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        r.j.old.dump(out/"summary.json", summary)
    print(summary["totals"], "passed", summary["passed"])


if __name__ == "__main__":
    main()
