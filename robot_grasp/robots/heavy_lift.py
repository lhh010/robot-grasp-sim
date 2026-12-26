"""SO-101 heavy boxes: paired grip and lift interventions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import mujoco as mj

from robot_grasp.robots import novel_physics as p
from robot_grasp.so101.novel_lift_exit import quintic

DIMS = {"dev": ((53,24,18),(50,27,20),(60,30,21),(64,37,24)),
        "holdout": ((52,23,18),(54,26,20),(57,29,21),(63,34,23),(68,38,26))}
SEEDS = {"dev": range(6021000,6021004), "holdout": range(6020100,6020112)}
PROFILES = ("baseline","quintic")
GRIPS = (.60,.75)
KEY = "100g_mu1.0"
PHYSICS = {KEY:p.PHYSICS[KEY]}
MODES = tuple(f"{k}_{g}" for k in PROFILES for g in GRIPS)


class HeavyTrial(p.PhysicalTrial):
    profile = "baseline"

    def plan(self):
        return super().plan(lift_progress=quintic if self.profile=="quintic" else None)


def compare(trial,obs):
    profiles = {}
    for name in PROFILES:
        trial.profile = name
        profiles[name] = p.run_arm(trial,obs,physics=PHYSICS,grips=GRIPS)
    return dict(input=obs,profiles=profiles)


def block(job):
    split,i,j,out = job
    vision = p.pick.vision
    item = vision.Fixture(f"{split}_{i}","box",DIMS[split][i])
    m = vision.scene(item)
    p.pick.physics(m,m.geom("desk").id,m.geom("shape").id)
    d = mj.MjData(m)
    trial = HeavyTrial("so101",item)
    with mj.Renderer(m,height=vision.PIXELS,width=vision.PIXELS) as renderer:
        rows = [compare(trial,p.pick.observed_fixture(item,s,m,d,renderer))
                for s in SEEDS[split][j:j+2]]
    raw = json.dumps(rows,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    (out/f"{item.key}-{j:02}.json.gz").write_bytes(gzip.compress(raw,mtime=0))


def collect(split,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(split,i,j,out) for i in range(len(DIMS[split])) for j in range(0,len(SEEDS[split]),2)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def runs(row):
    return [r for k in PROFILES for r in row["profiles"][k]["values"].get(KEY,[None,None])]


def validate(rows,split):
    expected = {(f"{split}_{i}",s):dims for i,dims in enumerate(DIMS[split]) for s in SEEDS[split]}
    paired = [dict(input=r["input"],arms=r["profiles"]) for r in rows]
    p.validate_pairs(paired,expected,arms=PROFILES,physics=PHYSICS,grips=GRIPS)
    for row in rows:
        if len({r["initial"] for r in runs(row) if r})>1:
            raise ValueError("different initial states")
        hashes = [a["path_hash"] for a in row["profiles"].values() if a["status"]=="admitted"]
        if len(set(hashes))!=len(hashes):
            raise ValueError("duplicate profiles")


def describe(rows):
    columns = dict(zip(MODES,zip(*(runs(row) for row in rows))))
    scores = {m:list(map(p.flags,col)) for m,col in columns.items()}
    report = {}
    for m,items in scores.items():
        counts = {k:sum(x[k] for x in items) for k in items[0]}
        counts["first_collision"] = dict(Counter(
            r["result"]["collisions"][0]["phase"] for r in columns[m] if r and r["result"]["collision"]))
        report[m] = counts
    paired = {}
    for i,j in ((0,1),(2,3),(0,2),(1,3)):
        left,right = MODES[i],MODES[j]
        pairs = list(zip(scores[left],scores[right]))
        paired[f"{left}_to_{right}"] = {
            k:dict(new=sum(b[k] and not a[k] for a,b in pairs),
                   removed=sum(a[k] and not b[k] for a,b in pairs)) for k in pairs[0][0]}
    return dict(n=len(rows),modes=report,paired=paired,
                oracle=sum(any(x["strict"] for x in group) for group in zip(*scores.values())))


def summarize(rows,split):
    validate(rows,split)
    return dict(all=describe(rows),by_identity={
        k:describe([r for r in rows if r["input"]["identity"]==k])
        for k in sorted({r["input"]["identity"] for r in rows})})


def run_cli(description,splits,collect,summarize):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--split",choices=splits,required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect",action="store_true")
    mode.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.collect:
        collect(args.split,args.out,args.workers)
    report = summarize(p.cal.load(args.read or args.out),args.split)
    (args.out/"summary.json").write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n",
                                         encoding="utf8",newline="\n")


def main():
    run_cli(__doc__,DIMS,collect,summarize)


if __name__=="__main__":
    main()
