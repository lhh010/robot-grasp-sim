"""SO-101 R5: shorten lift and carry independently on paired depth observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import novel_height_factorial as h

DIMS = {"dev": ((49,24,18),(55,26,19),(47,29,20),(61,33,22)),
        "holdout": ((53,23,18),(48,25,19),(56,27,20),(58,31,21),(66,36,24))}
SEEDS = {"dev": range(5961000,5961004), "holdout": range(5960100,5960112)}
TIMES = {"baseline": (1.15,1.50), "lift": (.92,1.50),
         "carry": (1.15,1.20), "both": (.92,1.20)}


class TimingTrial(h.FactorTrial):
    mode = "baseline"

    def plan(self):
        lift, carry = TIMES[self.mode]
        return h.a.ActionTrial.plan(self, lift_s=lift, carry_s=carry)

    def execute(self, paths):
        result = super().execute(paths)
        self.audit["phases"] = {
            name: [len(q)-1, hashlib.sha256(np.asarray(q,dtype="<f8").tobytes()).hexdigest()]
            for name,q in paths}
        return result


def run_block(job):
    split, i, start, out = job
    item = h.vision.Fixture(f"{split}_{i}", "box", DIMS[split][i])
    model = h.vision.scene(item)
    h.pick.physics(model,model.geom("desk").id,model.geom("shape").id)
    d = mj.MjData(model)
    e = TimingTrial(item)
    rows = []
    with mj.Renderer(model,height=h.vision.PIXELS,width=h.vision.PIXELS) as renderer:
        for seed in SEEDS[split][start:start+2]:
            obs = h.pick.observed_fixture(item,seed,model,d,renderer)
            pair = h.heights(obs["candidate"])["baseline"]
            values = {}
            for mode in TIMES:
                e.mode = mode
                values[mode] = h.pack(e,h.trial(e,obs,pair))
            rows.append(dict(input=obs,values=values))
    raw = json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    (out/f"{item.key}-{start:02}.json.gz").write_bytes(gzip.compress(raw,mtime=0))


def validate(rows, split):
    wanted = {(f"{split}_{i}",s):dims for i,dims in enumerate(DIMS[split]) for s in SEEDS[split]}
    if len(rows)!=len(wanted) or {(c["input"]["identity"],c["input"]["seed"]) for c in rows}!=set(wanted):
        raise ValueError("incomplete timing cohort")
    for c in rows:
        obs,v = c["input"],c["values"]
        key = obs["identity"],obs["seed"]
        assert tuple(obs["dimensions_mm"])==wanted[key] and set(v)==set(TIMES)
        assert len({x["result"]["initial_hash"] for x in v.values()})==1
        hashes = {}
        for m,x in v.items():
            r = x["result"]
            assert (r["identity"],r["seed"])==key and r["nominal_grip_N"]==h.GRIP
            if r["status"]!="executed":
                assert not r["success"] and x["audit"] is None
                continue
            assert (r["pick_tcp_m"],r["place_release_tcp_m"])==h.heights(obs["candidate"])["baseline"]
            assert r["placement"]==h.pick.support.placement(r["settle"],r["release"]["released"])
            assert r["success"]==bool(r["lift"] and r["placement"] and not r["collision"])
            phases = x["audit"]["phases"]
            expected = dict(approach=1.6,lower=1.05,close=.82,lift=TIMES[m][0],
                            carry=TIMES[m][1],place=1.15,release=.62,retreat=.92)
            assert set(phases)==set(expected)
            for name,(steps,digest) in phases.items():
                assert steps==round(expected[name]/h.pick.bench.DT)
                assert hashes.setdefault((name,steps),digest)==digest
            assert abs(x["audit"]["duration_s"]-sum(expected.values()))<1e-8


def flags(x):
    return dict(h.labels(x),mutual=bool(x["audit"] and "first_mutual" in x["audit"]["boundary"]))


def compare(rows, old, new):
    pairs = [(flags(c["values"][old]),flags(c["values"][new])) for c in rows]
    return {k:dict(new=sum(b[k] and not a[k] for a,b in pairs),
                   removed=sum(a[k] and not b[k] for a,b in pairs)) for k in pairs[0][0]}


def eligible(delta):
    return (delta["strict"]["new"]>0 and not delta["strict"]["removed"]
            and not any(v["new"] for k,v in delta.items() if k!="strict"))


def describe(rows):
    contrasts = [(m,n) for m,n in (("baseline","lift"),("baseline","carry"),
                 ("baseline","both"),("lift","both"),("carry","both"))]
    return dict(totals={m:h.metrics([c["values"][m] for c in rows]) for m in TIMES},
                contrasts={f"{m}->{n}":compare(rows,m,n) for m,n in contrasts})


def summarize(rows,split):
    validate(rows,split)
    result = describe(rows)
    choices = [m for m in TIMES if m!="baseline" and eligible(result["contrasts"]["baseline->"+m])]
    def rank(m):
        return (-result["contrasts"]["baseline->"+m]["strict"]["new"],sum(TIMES[m]))
    result["selected"] = min(choices,key=rank) if choices and split=="dev" else None
    for field in ("identity","seed"):
        result["by_"+field] = {str(v):describe([r for r in rows if r["input"][field]==v])
                               for v in sorted({r["input"][field] for r in rows})}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=tuple(SEEDS),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--read",type=Path)
    args = p.parse_args()
    s = args.split
    args.out.mkdir(exist_ok=True,parents=True)
    if not args.read:
        jobs = [(s,i,j,args.out) for i in range(len(DIMS[s])) for j in range(0,len(SEEDS[s]),2)]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(run_block,jobs))
    summary = summarize(h.load(args.read or args.out),s)
    (args.out/"summary.json").write_text(json.dumps(summary,sort_keys=True,indent=2,allow_nan=False)+"\n",
                                         encoding="utf8",newline="\n")


if __name__=="__main__":
    main()
