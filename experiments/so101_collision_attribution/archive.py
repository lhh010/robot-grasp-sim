"""Archive or validate row groups; run from repository root."""
import argparse
import gzip
import json
import platform
from pathlib import Path

import mujoco
import numpy

from robot_grasp.so101.collision_attribution import SEEDS, summarize

def encode(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),
                      allow_nan=False).encode()

def archive(src,dst,split):
    rows=json.loads((src/"rows.json").read_text())
    assert summarize(rows,split)==json.loads((src/"summary.json").read_text())
    # Seed blocks keep paired fixtures together. Compression is reproducible.
    for seed in SEEDS[split]:
        group=[r for r in rows if r["seed"]==seed]
        (dst/f"{split}-{seed}.json.gz").write_bytes(gzip.compress(encode(group),mtime=0))
    (dst/f"{split}_summary.json").write_bytes(encode(summarize(rows,split))+b"\n")
    verify(dst,split)

def verify(dst,split):
    rows=[r for seed in SEEDS[split] for r in json.loads(gzip.decompress((dst/f"{split}-{seed}.json.gz").read_bytes()))]
    assert summarize(rows,split)==json.loads((dst/f"{split}_summary.json").read_text())
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=SEEDS)
    p.add_argument("--src",type=Path)
    p.add_argument("--dst",type=Path,default=Path(__file__).parent)
    a=p.parse_args()
    if a.src:
        archive(a.src,a.dst,a.split)
    print(len(verify(a.dst,a.split)),platform.python_version(),mujoco.__version__,numpy.__version__)
