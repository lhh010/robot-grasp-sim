"""Matched pressure-center sensor audit on the two-position archive."""
import argparse
import json
import lzma
from pathlib import Path

import numpy as np
from robot_grasp.so101 import relative_motion as a

q,s,r,v,g = a.q,a.s,a.r,a.v,a.g
ROOT = Path("experiments/motion_budget")
BOUNDS = (.25,.5,1.)


def allowance(delta,mass,b):
    d = np.asarray(delta,dtype=float)
    if (d.shape!=(2,) or not np.isfinite(d).all() or not np.isfinite([mass,b]).all()
            or d@d<=0 or mass<=0 or b<0):
        raise ValueError("invalid uncertainty inputs")
    return float(2*b*mass*np.abs(d).sum()/(d@d))


def evaluate(data,device,old):
    row = data["row"]
    args = row["args"]
    if args!=old["args"] or row["offset"]!=old["offset"]:
        raise ValueError("case identity")
    initial = (v.CAM[2]-s.w.codec.decode(row["before"]).astype(float))*1000
    ref = np.quantile(initial[initial>5],.9)
    fits = device["results"]["calibrated"]
    z = data["second"]["move"]
    first,second = [a.observe(x["depth"],ref,fits) for x in (row,z)]
    delta = second[0]-first[0] if first and second else None
    inside = bool(first and second and first[1] and second[1])
    masses,centers = [],[]
    for i,x in enumerate((row,z)):
        keys = [*args[:5],None,None]
        keys[3] += i*2000
        raw = [[p[:3] for p in step] for step in x["contacts"]]
        scale = s.w.integrate(s.w.pack(raw),[*device["origin"],device["angle"]],104)
        obs = r.table_scale.decide(*r.table_scale.sample(dict(args=keys,scale=scale),"stress"),800)
        masses.append(obs["estimate"] if obs["light"] is not None else None)
        centers.append(q.center_measurements(x["contacts"],device,args[4]+i*1000000)[:2])
    record = dict(args=args,offset=row["offset"])
    for mode,x,y in zip(("grid","moment"),*centers,strict=True):
        result = a.solve(masses,delta,None if x is None or y is None else y-x,inside)
        record[mode] = result["protected"]
        if mode=="moment" and any(result[k]!=old[k] for k in ("protected","reason","estimate")):
            raise ValueError("reference drift")
    for b in BOUNDS:
        key = str(b)
        record[key] = record["moment"]
        if record[key] is True:
            extra = allowance(delta[1]-delta[0],np.mean(masses),b)
            if result["estimate"]+4+extra>=145:
                record[key] = None
    return record


def analyze(split):
    probe = json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes()))
    devices = {k:g.hardware(probe,k) for k in a.SEEDS[split]}
    source = a.ROOT/split
    old = json.loads((source/"summary.json").read_bytes())["cases"]
    rows = (x for p in sorted(source.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes())))
    cases = []
    for x,y,job in zip(rows,old,a.jobs(split),strict=True):
        raw = x["row"]
        if (*raw["args"],raw["neighbor_g"],raw["offset"])!=job:
            raise ValueError("cohort mismatch")
        cases.append(evaluate(x,devices[job[4]],y))
    groups = {}
    for label in ("-4","0","4","all"):
        sub = [x for x in cases if label=="all" or str(x["offset"])==label]
        groups[label] = {m:q.d.count(sub,m) for m in ("grid","moment",*map(str,BOUNDS))}
        groups[label]["n"] = len(sub)
    accepted = all(not x["grid"]["heavy_as_light"] and x["grid"]["light"]>=x["n"]/4
                   for x in groups.values())
    return dict(cases=cases,groups=groups,passed=True,accepted=accepted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("collect","verify"))
    parser.add_argument("--split",choices=tuple(a.SEEDS),default="dev")
    parser.add_argument("--root",type=Path,default=ROOT)
    opt = parser.parse_args()
    if opt.split=="holdout" and not json.loads((opt.root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development replay failed")
    result = analyze(opt.split)
    out = opt.root/opt.split/"summary.json"
    if opt.action=="verify":
        if result!=json.loads(out.read_bytes()):
            raise ValueError("replay drift")
    else:
        out.parent.mkdir(parents=True,exist_ok=False)
        r.write_json(out,result)
    print(result["accepted"],result["groups"]["all"])


if __name__=="__main__":
    main()
