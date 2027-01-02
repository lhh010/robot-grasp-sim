"""Paired registered-object height evidence and silent reference replacement."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import edge_side as side

ROOT = Path("experiments/reference_height")
base, vision, edge = side.base, side.vision, side.edge
SEEDS = {"dev":range(10401000,10401004),"holdout":range(10402000,10402012)}
ITEMS = {"dev":[(32,36,41),(36,34,43)],
         "holdout":[(30,34,40),(32,38,42),(34,34,43),(36,38,44),(38,34,41)]}
SCREENS = ("none","front","both")
STREAMS = ("original","reject","valid","plus","minus","missing","marker","mismatch","expired","silent")


def jobs(split):
    return [(seed,*dims,screen,pad) for seed in SEEDS[split] for dims in ITEMS[split]
            for screen in SCREENS for pad in (0,2,6)]


def capture(job):
    seed,w,l,h,screen,pad = job
    current = side.capture((seed,w,l,h,2 if pad==0 else pad,screen,bool(pad)),".08 .80 .12",0)
    def reference(offset,height):
        return side.capture((seed+offset,w,l,height,0,"none",False))["frames"]["top"]
    return dict(job=list(job),frames=current["frames"],reference=reference(100000,h-pad),
                other=reference(200000,h))


def marker(frame):
    if frame is None:
        return None
    obs = base.observe(frame,"top")
    pts = obs["world"][obs["red"]]
    if len(pts)<6 or np.ptp(pts[:,:2],axis=0).max()>.018:
        return None
    return float(np.median(pts[:,2])*1000)


def record(row,stream):
    if stream not in STREAMS:
        raise ValueError(stream)
    if stream=="missing":
        return None,"missing"
    if stream=="silent":
        return row["other"],"valid"
    rgb,depth = row["reference"]
    if stream in ("plus","minus"):
        raw = vision.decode(depth,"<u2",(side.N,side.N)).astype(int)
        shifted = np.where(raw>0,raw+(3 if stream=="plus" else -3),0)
        depth = vision.encode(np.clip(shifted,0,65535).astype("<u2"))
    if stream=="marker":
        im = vision.decode(rgb,"u1",(side.N,side.N,3)).copy()
        im[:,:,0] = 0
        rgb = vision.encode(im)
    return [rgb,depth],stream if stream in ("mismatch","expired") else "valid"


def decide(active,current,reference,status):
    if status!="valid" or current is None:
        return dict(admit=False,delta=None)
    ref = marker(reference)
    if ref is None:
        return dict(admit=False,delta=None)
    delta = current-ref
    return dict(admit=active and abs(delta)+.4<1.2,delta=delta)


def evaluate(row):
    frames = row["frames"]
    active = side.decide(frames,"active")
    current = marker(frames["top"])
    result = dict(job=row["job"],views=active["frames"],original=dict(admit=active["admit"]),
                  reject=dict(admit=False))
    for key in STREAMS[2:]:
        result[key] = decide(active["admit"],current,*record(row,key))
    return result


def stats(cases):
    out = {}
    for k in STREAMS:
        right = sum(c[k]["admit"] and not c["job"][-1] for c in cases)
        wrong = sum(c[k]["admit"] and bool(c["job"][-1]) for c in cases)
        out[k] = dict(correct=right,wrong=wrong,reject=len(cases)-right-wrong,
                      avoided=sum(bool(c["job"][-1]) and c["original"]["admit"] and not c[k]["admit"] for c in cases),
                      lost=sum(not c["job"][-1] and c["original"]["admit"] and not c[k]["admit"] for c in cases))
    return out


def analyze(rows,split):
    if [tuple(r["job"]) for r in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases = [evaluate(r) for r in rows]
    def group(index):
        return {str(k):stats([c for c in cases if c["job"][index]==k])
                for k in sorted({c["job"][index] for c in cases})}
    total = stats(cases)
    visible = [c for c in cases if not c["job"][-1] and c["job"][-2]!="both"]
    passed = (all(not total[k]["wrong"] for k in STREAMS[2:])
              and all(total[k]["reject"]==len(cases) for k in ("missing","marker","mismatch","expired"))
              and total["valid"]["avoided"]>0
              and stats(visible)["valid"]["correct"]>=.7*len(visible))
    return dict(cases=cases,total=total,seeds=group(0),thickness=group(-1),screen=group(-2),passed=passed)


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
