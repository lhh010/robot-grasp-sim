"""Clock, downsampling and fault onset audit on frozen alpha.109 data."""
import argparse
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import unload_risk as risk

ROOT = Path("experiments/unload_timing")
OFFSETS = (-20,-10,-5,0,5,10,20)
ONSETS = (400,420,430,450,500,600)
BASELINES = {"normal":"normal_0","empty":"empty_0","phase":"phase_0","onset":"onset_600"}


def windows(job,z):
    raw = z[:,:3]
    faulty = risk.sim.false_empty(raw)
    for name,signal in (("normal",raw),("empty",faulty)):
        for delta in OFFSETS:
            yield f"{name}_{delta}",signal[90+delta:750+delta]
    # Keep the original noise sequence, including the original phase-zero sample.
    noisy = risk.observe(job,z,"empty_noise")
    rng = np.random.default_rng([110,*job[:5]])
    history = faulty[80:90]+rng.normal(size=(10,3))*[.0005*9.81,.01,.01]
    extended = np.vstack([history,noisy])
    t = np.arange(660)
    for phase in range(10):
        last = t-(t-phase)%10
        yield f"phase_{phase}",extended[last+10]
    for onset in ONSETS:
        signal = raw[90:750].copy()
        mask = (np.arange(90,750)>=onset) & (signal[:,0]<.015*9.81)
        signal[mask,0] = 0.
        yield f"onset_{onset}",signal


def evaluate(job,z,tree,original):
    if list(job)!=original["job"]:
        raise ValueError("input job changed")
    case = dict(job=list(job))
    for name,signal in windows(job,z):
        case[name] = dict(rule=risk.candidate(signal),tree=risk.predict(tree,signal))
    for group,condition in BASELINES.items():
        key = {"phase":"empty_noise_slow","onset":"empty"}.get(group,group)
        if case[condition]!=original[key]:
            raise ValueError(f"frozen policy mismatch {key}")
    return case


def stats(cases):
    out = {}
    for name in cases[0]:
        if name=="job":
            continue
        baseline = BASELINES[name.split("_")[0]]
        data = {}
        for mode in ("rule","tree"):
            hits = sum(c[name][mode] and c["job"][-2]==0 for c in cases)
            wrong = sum(c[name][mode] and c["job"][-2]!=0 for c in cases)
            data[mode] = dict(correct=hits,wrong=wrong,reject=len(cases)-hits-wrong,
                new_wrong=sum(c[name][mode] and not c[baseline][mode] and c["job"][-2]!=0 for c in cases),
                lost=sum(not c[name][mode] and c[baseline][mode] and c["job"][-2]==0 for c in cases))
        out[name] = data
    return out


def audit(split):
    folder = risk.ROOT/split
    model = risk.train(risk.ROOT)
    if model!=json.loads((risk.ROOT/"model.json").read_bytes()):
        raise ValueError("model drift")
    if risk.manifest(risk.ROOT)!=json.loads((risk.ROOT/"frozen.json").read_bytes()):
        raise ValueError("development drift")
    report = folder/"summary.json"
    old = json.loads(report.read_bytes())["cases"]
    files = sorted(folder.glob("*.xz"))
    cases = []
    for path,ref,expected in zip(files,old,risk.jobs(split),strict=True):
        job,z = risk.base.load(path)
        if tuple(job)!=expected:
            raise ValueError("cohort drift")
        cases.append(evaluate(job,z,model["tree"],ref))
    total = stats(cases)
    passed = all(z["tree"]["wrong"]==0 and z["tree"]["correct"]>=.75*len(cases)/7
                 for z in total.values())
    return dict(cases=cases,total=total,passed=passed,
                sources={p.name:risk.digest(p) for p in [report,*files]},
                seeds={str(s):stats([c for c in cases if c["job"][0]==s]) for s in risk.SEEDS[split]},
                support={f"{p}_{k}":stats([c for c in cases if c["job"][-2:]==[p,k]])
                         for p in risk.base.PADS for k in risk.sim.LIMITS if p or k=="free"})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("replay","verify"))
    parser.add_argument("--root",type=Path,default=ROOT)
    opt = parser.parse_args()
    for split in risk.SEEDS:
        data = audit(split)
        path = opt.root/(split+".json")
        if opt.action=="replay":
            with path.open("x",encoding="utf8",newline="\n") as f:
                json.dump(data,f,separators=(",",":"),allow_nan=False)
                f.write("\n")
        elif json.loads(path.read_bytes())!=data:
            raise ValueError("replay drift")
        print(split,data["passed"])
