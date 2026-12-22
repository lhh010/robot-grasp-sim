"""Retrospective pinned v061 contact failures plus one exact clean control."""
import argparse
import gzip
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from robot_grasp.so101 import retention_chronology as r

REF="49e068299f50c2e0c1ef724099a5acbb9fb672ff"
ROOT="experiments/so101_collision_attribution/"

def prior_rows():
    files=subprocess.check_output(["git","ls-tree","-r","--name-only",REF],text=True).splitlines()
    data={"historical":[],"holdout":[],"replay":[]}
    for path in files:
        for group in data:
            if path.startswith(ROOT+group+"-") and path.endswith(".json.gz"):
                data[group].extend(json.loads(gzip.decompress(subprocess.check_output(["git","show",REF+":"+path]))))
    assert len(data["historical"])==12 and len(data["holdout"])==60 and len(data["replay"])==2
    prev=data["historical"]+[row for row in data["holdout"] if row["lanes"]["extension"].get("damage") or
                            (row.get("extension")!=row.get("baseline") and row["lanes"]["extension"].get("collision"))]
    prev += [row for row in data["replay"] if row["seed"]==5720100]
    assert len(prev)==21 and len({(x["case"],x["seed"]) for x in prev})==21
    return prev

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=4)
    a=p.parse_args();rows=prior_rows();lookup={c.name:c for c in r.yaw.old.CASES}
    with np.load(r.yaw.base.OUT/"actors.npz",allow_pickle=False) as f:
        fn=partial(r.run_one,weights=dict(f),split="historical")
    with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as p:
        out=list(p.map(fn,[(lookup[x["case"]],x["seed"]) for x in rows]))
    # JSON normalization for tuples if needed; compare every previous lane including trace.
    for x,o in zip(out,rows):
        exact=json.loads(json.dumps(r.strip(x)["lanes"]))==o["lanes"]
        x["historical"]=dict(ref=REF,exact_lanes=exact,extension=o["extension"],path=o["lanes"]["extension"].get("path"))
    a.out.mkdir(parents=True,exist_ok=True)
    r.yaw.base.write_json(a.out/"rows.json",out)
if __name__=="__main__":main()
