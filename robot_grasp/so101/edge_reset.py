"""Bounded silhouette fallback on previously rejected live camera logs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import gzip
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import live_recovery as live

q,p,s,r = live.q,live.p,live.s,live.recovery


def fuse(frames):
    image = frames[0].copy()
    resets = []
    for frame in frames[1:]:
        a,b = image[r.ROI],frame[r.ROI]
        valid = r.valid(b)
        overlap = valid & r.valid(a)
        bad = overlap & (np.abs(a-b)>.001)
        flipped = (q.vision.CAM[2]-a>.005)!=(q.vision.CAM[2]-b>.005)
        reset = not overlap.any() or int(bad.sum())>4 or bool(np.any(bad & ~flipped))
        resets.append(bool(reset))
        if reset:
            image = frame.copy()
        else:
            a[valid] = b[valid]
    return image,resets


def proposal(depth):
    original = q.vision.propose(depth)
    return q.selected(q.contour_plan(depth,original)[0])[1]


def fallback_input(row):
    if row["input"]["candidate"] is not None:
        raise ValueError("fallback only after rejection")
    obs = row["input"]
    rng = live.rng_for(obs["seed"],int(obs["identity"].split("_")[-1]))
    clean = [r.decode(f) for f in row["exposures"]]
    if len(clean)!=3 or obs["qpos"]!=row["exposures"][-1]["qpos"] or obs["qvel"]!=row["exposures"][-1]["qvel"]:
        raise ValueError("wrong decision state")
    masked = [r.masked(f,row["case"],j,rng) for j,f in enumerate(clean)]
    image,resets = fuse(masked)
    candidate = proposal(image)
    if candidate is None:
        return None
    current = dict(obs,candidate=candidate,observation=q.vision.propose(image),
                   depth_sha256=hashlib.sha256(image.tobytes()).hexdigest())
    return current,resets,clean[-1]


def recover(row):
    result = fallback_input(row)
    if result is None:
        return None
    current,resets,clean = result
    item = q.vision.Fixture(current["identity"],current["shape"],tuple(current["dimensions_mm"]))
    trial = live.Trial("so101",item)
    trial.models = s.frozen()
    key = row["physics"]
    arm = p.run_arm(trial,current,physics={key:s.PHYSICS[key]},grips=live.POLICIES)
    return dict(input=current,arms={"so101":arm},physics=key,case=row["case"],resets=resets,
                error=live.divergence(current["candidate"],proposal(clean)))


def motion(rows,split):
    seeds = list(live.SEEDS[split])
    index = {(a["input"]["identity"],a["input"]["seed"],a["physics"]):a for a in rows}
    result = []
    for (name,seed,key),row in index.items():
        nxt = index[name,seeds[(seeds.index(seed)+1)%len(seeds)],key]
        a,b = [r.decode(x["exposures"][0]) for x in (row,nxt)]
        first = r.masked(a,"strips",0,None)
        second = r.masked(b,"strips",1,None)
        image,resets = fuse([first,second,second])
        candidate = proposal(image)
        result.append(dict(seed=seed,identity=name,physics=key,reset=resets[0],
                           accepted=candidate is not None,
                           false_accept=live.divergence(candidate,proposal(b))["false_accept"]
                           if candidate is not None else False))
    return result


def summarize(rows,recovered,moves,shape):
    keys = lambda a:(a["input"]["identity"],a["input"]["seed"],a["physics"])
    sources = {keys(a):a for a in rows if a["input"]["candidate"] is None}
    if len(set(map(keys,recovered)))!=len(recovered):
        raise ValueError("duplicate recovery")
    expected = {}
    for key,source in sources.items():
        result = fallback_input(source)
        if result is not None:
            expected[key] = result
    if set(expected)!=set(map(keys,recovered)):
        raise ValueError("missing or unexpected recovered candidate")
    models = s.frozen()
    flags = []
    for a in recovered:
        original = sources[keys(a)]
        current,resets,clean = expected[keys(a)]
        if (a["case"]!=original["case"] or resets!=a["resets"]
                or not q.matches_archive(current["observation"],a["input"]["observation"])
                or any(current[k]!=a["input"][k] for k in current if k!="observation")
                or live.divergence(current["candidate"],proposal(clean))!=a["error"]):
            raise ValueError("different recovery state")
        obs = a["input"]
        dimensions = {(obs["identity"],obs["seed"]):tuple(obs["dimensions_mm"])}
        key = a["physics"]
        p.validate_pairs([a],dimensions,arms=("so101",),physics={key:s.PHYSICS[key]},
                         grips=(.60,.60),shape=shape)
        flags.append(list(map(p.flags,live.verify_runs(a,models))))
    results = {}
    for i,k in enumerate(live.POLICIES):
        before = sum(p.flags(a["arms"]["so101"]["values"].get(a["physics"],[None,None])[i])["strict"]
                     for a in rows)
        counts = {f:sum(x[i][f] for x in flags) for f in p.flags(None)}
        results[k] = dict(before=before,after=before+counts["strict"],added=counts)
    return dict(n=len(rows),recovered=len(recovered),policies=results,
                by_case={k:sum(x["case"]==k for x in recovered) for k in live.CASES},
                false_accept=sum(x["error"]["false_accept"] for x in recovered),
                motion={k:sum(x[k] for x in moves) for k in ("accepted","reset","false_accept")})


def evaluate(split,out,read=None):
    out.mkdir(parents=True,exist_ok=True)
    report = {}
    for shape in s.SHAPES:
        rows = p.cal.load(live.ROOT/split/shape)
        if read:
            data = json.loads(gzip.decompress((read/f"{shape}.json.gz").read_bytes()))
            recovered,moves = data["recovered"],data["motion"]
            if moves!=motion(rows,split):
                raise ValueError("motion replay mismatch")
        else:
            with ProcessPoolExecutor(4) as pool:
                recovered = list(filter(None,pool.map(recover,[a for a in rows if a["input"]["candidate"] is None])))
            moves = motion(rows,split)
            raw = json.dumps(dict(recovered=recovered,motion=moves),allow_nan=False).encode()
            (out/f"{shape}.json.gz").write_bytes(gzip.compress(raw,mtime=0))
        report[shape] = summarize(rows,recovered,moves,shape)
    live.m.write(out/"summary.json",report)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=live.DIMS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--read",type=Path)
    args = parser.parse_args()
    evaluate(args.split,args.out,args.read)
