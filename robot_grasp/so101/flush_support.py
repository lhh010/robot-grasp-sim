"""Matched pad appearance counterexamples to low camera edge decisions."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import edge_side as side

ROOT = Path("experiments/flush_support")
SEEDS = {"dev":range(10301000,10301004),"holdout":range(10302000,10302012)}
ITEMS = {"dev":[(32,36,42,2),(36,38,41,6)],
         "holdout":[(30,36,40,2),(32,34,41,6),(34,38,43,2),(36,36,44,6),(38,34,42,2)]}
SCREENS = ("none","front","both")
SUPPORTS = ("direct","gray_inset","green_inset","gray_flush","green_flush")
MODES = (*side.MODES,"both","abstain")
base, vision, edge = side.base,side.vision,side.edge


def jobs(split):
    return [(seed,*dims,screen,support) for seed in SEEDS[split] for dims in ITEMS[split]
            for screen in SCREENS for support in SUPPORTS]


def capture(job):
    kind = job[-1]
    color = ".08 .80 .12" if kind.startswith("green") else ".4 .4 .4"
    inset = 0 if kind.endswith("flush") else .005
    row = side.capture((*job[:-1],kind!="direct"),color,inset)
    return dict(row,job=list(job))


def decide(frames):
    result = {m:side.decide(frames,m) for m in side.MODES}
    result["both"] = dict(admit=result["front"]["admit"] and result["back"]["admit"],
                          frames=result["upper"]["frames"])
    result["abstain"] = dict(admit=False,frames=1)
    return result


def difference(x,y):
    rgb,depth = (side.N,side.N,3),(side.N,side.N)
    a,b = (vision.decode(f[0],"u1",rgb) for f in (x,y))
    d,e = (vision.decode(f[1],"<u2",depth) for f in (x,y))
    return int(np.count_nonzero(np.any(a!=b,axis=2)|(d!=e)))


def stats(cases):
    out = {}
    for mode in MODES:
        correct = sum(c[mode]["admit"] and c["job"][-1]=="direct" for c in cases)
        wrong = sum(c[mode]["admit"] and c["job"][-1]!="direct" for c in cases)
        out[mode] = dict(correct=correct,wrong=wrong,reject=len(cases)-correct-wrong,
                         frames=sum(c[mode]["frames"] for c in cases))
    return out


def analyze(rows,split):
    if [tuple(r["job"]) for r in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases = [dict(job=r["job"],**decide(r["frames"])) for r in rows]
    pairs = []
    for i in range(0,len(rows),len(SUPPORTS)):
        j = i+len(SUPPORTS)-1
        if rows[i]["xyz"][:2]!=rows[j]["xyz"][:2]:
            raise ValueError("unmatched positions")
        changes = {v:difference(rows[i]["frames"][v],rows[j]["frames"][v])
                   for v in ("top","front","back")}
        pairs.append(dict(initial=cases[i]["job"][:-1],changed_pixels=changes,
                          same_pixels=not any(changes.values()),
                          same_decisions=all(cases[i][m]==cases[j][m] for m in side.MODES)))
    def group(index):
        return {str(k):stats([c for c in cases if c["job"][index]==k])
                for k in sorted({c["job"][index] for c in cases})}
    total = stats(cases)
    visible = [c for c in cases if c["job"][-2]!="both" and c["job"][-1]=="direct"]
    passed = (not total["active"]["wrong"] and not group(-2)["both"]["active"]["correct"]
              and sum(c["active"]["admit"] for c in visible)>=.7*len(visible))
    return dict(cases=cases,pairs=pairs,total=total,screen=group(-2),support=group(-1),
                thickness=group(4),seeds=group(0),passed=passed)


def manifest(root):
    files = [Path(__file__),Path(side.__file__),Path(edge.__file__),Path(base.__file__),Path(vision.__file__),root/"PROTOCOL.md",
             *sorted((root/"dev").glob("*.xz")),root/"dev/summary.json"]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def guard(root):
    if not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    if manifest(root)!=json.loads((root/"frozen.json").read_bytes()):
        raise ValueError("frozen input changed")


def run(root,split,collect):
    if split=="holdout":
        guard(root)
    folder = root/split
    if collect:
        folder.mkdir()
        for i,job in enumerate(jobs(split)):
            with lzma.open(folder/f"{i:03}.xz","xb",preset=1) as f:
                f.write(json.dumps(capture(job),allow_nan=False).encode())
    rows = [json.loads(lzma.decompress(p.read_bytes())) for p in sorted(folder.glob("*.xz"))]
    result = analyze(rows,split)
    path = folder/"summary.json"
    if collect:
        base.write(path,result)
        if split=="dev" and result["passed"]:
            base.write(root/"frozen.json",manifest(root))
    elif json.loads(path.read_bytes())!=result:
        raise ValueError("replay drift")
    print(split,result["total"],result["passed"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["collect","verify"])
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--split",choices=SEEDS,default="dev")
    args = parser.parse_args()
    run(args.root,args.split,args.action=="collect")
