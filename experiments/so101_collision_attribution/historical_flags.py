"""Retrospective only: audit all newly selected v060 routes with legacy collision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess

import numpy as np
from robot_grasp.so101 import collision_attribution as audit

REF="2d56ff533347ca8910dd3b571b650676a6f7e95e"
ROOT="experiments/so101_terminal_yaw/"


def records():
    files=subprocess.check_output(["git","ls-tree","-r","--name-only",REF],text=True).splitlines()
    old=[]
    for path in files:
        if path.startswith(ROOT+"holdout-") and path.endswith(".json.gz"):
            old.extend(json.loads(gzip.decompress(subprocess.check_output(["git","show",REF+":"+path]))))
    assert len(old)==60 and len({(r["case"],r["seed"]) for r in old})==60
    return [r for r in old if r.get("extension") is not None and r.get("extension")!=r.get("baseline")
            and r["lanes"]["extension"].get("collision")]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    old=records()
    assert len(old)==12
    lookup={c.name:c for c in audit.yaw.old.CASES}
    with np.load(audit.yaw.base.OUT/"actors.npz",allow_pickle=False) as f:
        fn=partial(audit.run_one,weights=dict(f),split="holdout")
    with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
        rows=list(pool.map(fn,[(lookup[r["case"]],r["seed"]) for r in old]))
    for r,o in zip(rows,old):
        lane=r["lanes"]["extension"]
        stripped={k:v for k,v in lane.items() if k!="trace"}
        r["historical"]=dict(ref=REF,exact_lane=stripped==o["lanes"]["extension"],
              archived_candidate=o["extension"],archived_path=o["lanes"]["extension"]["path"])
    a.out.mkdir(parents=True,exist_ok=True)
    audit.yaw.base.write_json(a.out/"rows.json",rows)

if __name__=="__main__": main()
