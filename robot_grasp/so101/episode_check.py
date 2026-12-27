"""Independent paired acceptance run for the standalone episode command."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import single_episode as cli

f = cli.f
SIZES = {"dev": ((36,31),(49,47)),
         "holdout": ((29,26),(35,34),(42,39),(48,51),(53,57))}
SEEDS = {"dev":range(6191000,6191004),"holdout":range(6190100,6190112)}


def arguments(split,shape,i,j):
    return (shape,*SIZES[split][i],tuple(f.s.PHYSICS)[(i+j)%3],SEEDS[split][j],"strips")


def block(job):
    split,shape,i,j,out = job
    args = arguments(split,shape,i,j)
    pair = [cli.run(*args,blocked=flag) for flag in (False,True)]
    for row,directory in zip(pair,("clear","blocked")):
        raw = json.dumps(row,allow_nan=False,sort_keys=True,separators=(",",":")).encode()
        (out/directory/f"{shape}-{i}-{j:02}.json.gz").write_bytes(gzip.compress(raw,mtime=0))


def collect(split,out,workers):
    for name in ("clear","blocked"):
        (out/name).mkdir(parents=True,exist_ok=True)
    jobs = [(split,shape,i,j,out) for i in range(len(SIZES[split])) for j in range(len(SEEDS[split]))
            for shape in f.s.SHAPES]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def read_pair(folder,split,shape,i,j):
    pair = []
    args = arguments(split,shape,i,j)
    for name in ("clear","blocked"):
        path = folder/name/f"{shape}-{i}-{j:02}.json.gz"
        row = json.loads(gzip.decompress(path.read_bytes()))
        obs = row["result"]["input"]
        if ((obs["shape"],obs["dimensions_mm"][0],obs["dimensions_mm"][2],row["result"]["physics"],
             obs["seed"],row["case"])!=args or row["blocked"]!=(name=="blocked")
                or obs["dimensions_mm"][0]!=obs["dimensions_mm"][1]):
            raise ValueError("unexpected assignment")
        cli.verify(row)
        if row["blocked"] and row["extra"] is not None and row["result"]["arms"]["so101"]["values"]:
            raise ValueError("executed without valid fourth frame")
        pair.append(row)
    clear,blocked = pair
    if clear["frames"]!=blocked["frames"] or clear["extra"]!=blocked["extra"]:
        raise ValueError("mismatched scene or sensor history")
    if clear["extra"] is None and clear["result"]!=blocked["result"]:
        raise ValueError("changed execution without requesting a frame")
    return list(map(cli.summary,pair))


def summarize(folder,split):
    result = {}
    for shape in f.s.SHAPES:
        pairs = [read_pair(folder,split,shape,i,j) for i in range(len(SIZES[split]))
                 for j in range(len(SEEDS[split]))]
        summary = {}
        for mode,group in zip(("clear","blocked"),zip(*pairs)):
            policies = {}
            for policy in cli.POLICIES:
                flags = [v["actions"][policy]["flags"] for v in group]
                policies[policy] = {k:sum(x[k] for x in flags) for k in flags[0]}
            summary[mode] = dict(n=len(group),extra=sum(x["extra_frame"] for x in group),
                false_accept=sum(x["evaluation"]["false_accept"] for x in group),
                mean_wait_ms=float(np.mean([x["wait_ms"] for x in group])),policies=policies)
        def success(x):
            return int(x["actions"]["combined"]["flags"]["strict"])
        delta = np.array([np.mean([success(b)-success(a) for a,b in pairs if a["seed"]==seed])
                          for seed in SEEDS[split]])
        ix = np.random.default_rng(6191).integers(len(delta),size=(10000,len(delta)))
        result[shape] = dict(**summary,delta=float(delta.mean()),
                             interval=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=SIZES,required=True)
    parser.add_argument("--out",type=Path,required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--read",type=Path)
    group.add_argument("--collect",action="store_true")
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.collect:
        collect(args.split,args.out,args.workers)
    f.live.m.write(args.out/"summary.json",summarize(args.read or args.out,args.split))
