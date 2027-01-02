"""Friction postprocessing sensitivity on paired compliant probe trajectories."""
import argparse
import hashlib
import json
import lzma
import time
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import shear_probe as probe

ROOT = Path("experiments/shear_sensitivity")
SEEDS = {"dev":range(10601000,10601004),"holdout":range(10602000,10602012)}
ITEMS = {"dev":[(36,36,42,2),(40,38,43,6)],
         "holdout":[(34,36,40,2),(36,38,42,3),(38,38,43,4),(40,40,44,5),(42,38,45,6)]}
ITERATIONS = (0,5,20)
PRE,MOVE,STEPS,TIPS = probe.PRE,probe.MOVE,probe.STEPS,probe.TIPS


def jobs(split):
    return [(s,*item,k,n) for s in SEEDS[split] for item in ITEMS[split]
            for k in probe.KINDS for n in ITERATIONS]


def simulate(job):
    m,mass = probe.bench(job[:-1])
    m.opt.noslip_iterations = job[-1]
    d = mj.MjData(m)
    ids = {m.geom(k).id:i for i,k in enumerate((*TIPS,"table"))}
    target = m.geom("target").id
    force = np.empty(6)
    trace = []
    start = time.perf_counter_ns()
    for i in range(STEPS):
        # A compliant preload and ramp, followed by two passive constant-force returns.
        goal = .000125+.004*np.clip((i-PRE)/MOVE,0,1)
        command = np.clip(1100*(goal-d.qpos[-3])-3*d.qvel[-3],0,.65)
        d.qfrc_applied[-3:] = [command,-.012,-.012]
        mj.mj_step(m,d)
        loads = np.zeros(5)
        for j in range(d.ncon):
            pair = d.contact[j].geom
            mj.mj_contactForce(m,d,j,force)
            for g in pair:
                if g in ids:
                    loads[ids[g]] += force[0]
            if target in pair and m.geom("table").id not in pair and all(g not in ids for g in pair):
                loads[4] += force[0]
        trace.append([*d.qpos[-3:],*loads[:3],command,*loads[3:],*d.qpos[:-3]])
    return dict(job=list(job),mass=mass,trace=trace,elapsed_ns=time.perf_counter_ns()-start)


def integer_vote(signal):
    before,after = slice(PRE-probe.WINDOW,PRE),slice(-probe.WINDOW,None)
    ticks = np.rint(signal[:,1:3]*20000).astype(int)
    twice = np.rint(2*(np.median(ticks[after],0)-np.median(ticks[before],0))).astype(int)
    contact = all(np.all((np.rint(signal[s,3:6]*1000)>=3).mean(axis=0)>=.90) for s in (before,after))
    return bool(contact and twice[0]>=60 and abs(twice[0]-twice[1])<=20)


def evaluate(row):
    case = probe.evaluate(dict(row,job=row["job"][:-1]))
    case["iterations"] = row["job"][-1]
    case["integer"] = integer_vote(np.array(row["trace"])[:,:6])
    case["elapsed_ns"] = row["elapsed_ns"]
    return case


def analyze(rows,split):
    if [tuple(r["job"]) for r in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases = [evaluate(r) for r in rows]
    groups = {}
    passed = True
    for n in ITERATIONS:
        selected = [c for c in cases if c["iterations"]==n]
        baseline = [c for c in cases if c["iterations"]==0]
        z = probe.stats(selected)
        changed = [(a,b) for a,b in zip(baseline,selected,strict=True) if a["both"]!=b["both"]]
        pads = [(a,b) for a,b in changed if a["job"][-1]!="direct"]
        z.update(switched=len(changed),new_wrong=sum(b["both"] for a,b in pads),
                 removed_wrong=sum(a["both"] for a,b in pads),
                 disagreement=sum(c["integer"]!=c["both"] for c in selected),
                 median_ms=float(np.median([c["elapsed_ns"] for c in selected])/1e6))
        z["support"] = {k:probe.stats([c for c in selected if c["job"][-1]==k]) for k in probe.KINDS}
        z["passed"] = (z["both"]["correct"]>=len(selected)/4 and not z["both"]["wrong"]
                       and z["peak_N"]<=.95 and z["load_error_g"]<=5 and z["max_shift_mm"]<=6
                       and z["max_tilt_deg"]<=5 and not changed and not z["disagreement"])
        groups[str(n)] = z
        passed = passed and z["passed"]
    return dict(cases=cases,groups=groups,passed=passed)


write = probe.write


def manifest(root):
    files = [Path(__file__),Path(probe.__file__),root/"PROTOCOL.md",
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
                f.write(json.dumps(simulate(job),allow_nan=False).encode())
    rows = [json.loads(lzma.decompress(p.read_bytes())) for p in sorted(folder.glob("*.xz"))]
    result = analyze(rows,split)
    path = folder/"summary.json"
    if collect:
        write(path,result)
        if split=="dev" and result["passed"]:
            write(root/"frozen.json",manifest(root))
    elif json.loads(path.read_bytes())!=result:
        raise ValueError("replay drift")
    print(split,[v["both"] for v in result["groups"].values()],result["passed"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["collect","verify"])
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--split",choices=SEEDS,default="dev")
    args = parser.parse_args()
    run(args.root,args.split,args.action=="collect")
