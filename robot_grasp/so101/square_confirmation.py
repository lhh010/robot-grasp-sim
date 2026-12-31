"""Fresh confirmation cohort for the locked historical replay, no fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import square_calibration as s

ROOT = s.ROOT
SEEDS = range(9360100,9360112)
ITEMS = (("box",35,41),("box",44,51),("box",51,57),
         ("cylinder",39,46),("cylinder",48,55))


def jobs():
    return [("confirm",shape,w,h,k,m,1.) for k in SEEDS for shape,w,h in ITEMS for m in (135,155)]


def analyze(rows,probe):
    if [tuple(row["args"]) for row in rows]!=jobs():
        raise ValueError("incomplete cohort")
    devices = {k:s.device(probe,k) for k in SEEDS}
    cases = [s.evaluate(x,devices[x["args"][4]]) for x in rows]
    totals = {m:s.counts(cases,m) for m in s.MODES}
    physics = {k:sum(bool(x.get("outcome",{}).get(k)) for x in rows)
               for k in ("success","strict","collision","high","released","alarm")}
    delta = []
    for k in SEEDS:
        block = [x for x in cases if x["args"][4]==k]
        delta.append(s.counts(block,"calibrated")["light"]-s.counts(block,"offset")["light"])
    draws = np.random.default_rng(936).integers(12,size=(10000,12))
    totals["interval"] = np.quantile(np.asarray(delta)[draws].sum(1),[.025,.975]).tolist()
    a = totals["calibrated"]
    passed = (physics["strict"]==physics["released"]==120 and
              not any(physics[k] for k in ("collision","high","alarm")) and
              not a["heavy"] and a["light"]>=15 and a["light"]>totals["offset"]["light"]
              and totals["failed"]["inactive"]==120)
    return dict(physics=physics,totals=totals,passed=passed,cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("collect","verify"))
    parser.add_argument("--out",type=Path,default=ROOT/"confirm")
    opt = parser.parse_args()
    for line in (ROOT/"confirmation.sha256").read_text().splitlines():
        digest,name = line.split("  ")
        raw = Path(name).read_bytes()
        if not name.endswith(".xz"):
            raw = raw.replace(b"\r\n",b"\n")
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError("changed confirmation inputs")
    if not json.loads((ROOT/"holdout/summary.json").read_bytes())["passed"]:
        raise ValueError("historical gate")
    out = opt.out
    if opt.action=="collect":
        out.mkdir(parents=True,exist_ok=False)
        cohort = jobs()
        tasks = [(out/f"{i:03}.xz",cohort[i:i+2]) for i in range(0,len(cohort),2)]
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(s.r.collect_pair,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    result = analyze(rows,json.loads(lzma.decompress((ROOT/"probe.xz").read_bytes())))
    if opt.action=="collect":
        s.r.write_json(out/"summary.json",result)
    elif result!=json.loads((out/"summary.json").read_bytes()):
        raise ValueError("confirmation replay drift")
    print(result["passed"],result["physics"],result["totals"])


if __name__=="__main__":
    main()
