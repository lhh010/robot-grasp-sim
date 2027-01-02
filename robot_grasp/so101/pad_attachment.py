"""Paired release and co-lift stress cases for the residual table rule."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import residual_lift as lift_bench

ROOT = Path("experiments/pad_attachment")
SEEDS = {"dev":range(10801000,10801004),"holdout":range(10802000,10802012)}
ITEMS = {"dev":[(36,38,41,2),(40,36,43,6)],
         "holdout":[(34,38,41,2),(36,36,43,3),(38,38,44,4),(40,40,43,5),(42,38,44,6)]}
LIMITS = {"free":0.,"weak":.00008,"strong":.0008}
END,DOWN,PAUSE,PRE = lift_bench.END,lift_bench.DOWN,lift_bench.PAUSE,lift_bench.PRE
command = lift_bench.command


def jobs(split):
    return [(seed,*item,p,k) for seed in SEEDS[split] for item in ITEMS[split]
            for p in lift_bench.PADS for k in LIMITS if p or k=="free"]


def tension(gap,speed,limit,attached):
    if not attached or gap>limit:
        return 0.,False
    return (max(0.,400*gap+1.2*speed) if gap>0 else 0.),True


def simulate(job):
    m = lift_bench.model(job[:-1])
    limit = LIMITS[job[-1]]
    attached = limit>0
    gap = 0.
    force_z = 0.
    target = m.body("target").id
    pad = m.body("pad").id if job[-2] else None
    d = mj.MjData(m)
    ids = {m.geom(k).id:i for i,k in enumerate(("table","left","right"))}
    wrench = np.empty(6)
    rows = []
    for i in range(END):
        lift,force = command(i)
        d.ctrl[0] = lift
        # Counterbalance only the 80 g carriage assembly.
        d.qfrc_applied[-3] = .08*9.81
        d.qfrc_applied[-2:] = force if i<DOWN+120 else np.clip(
            -450*d.qpos[-2:]-2*d.qvel[-2:],-.2,.2)
        if pad is not None:
            gap = d.qpos[2]-d.qpos[9]-job[3]/2000
            force_z,attached = tension(gap,d.qvel[2]-d.qvel[8],limit,attached)
            d.xfrc_applied[target,2] = -force_z
            d.xfrc_applied[pad,2] = force_z
        mj.mj_step(m,d)
        loads = np.zeros(3)
        for j in range(d.ncon):
            mj.mj_contactForce(m,d,j,wrench)
            for geom in d.contact[j].geom:
                if geom in ids:
                    loads[ids[geom]] += wrench[0]
        rows.append([*loads,lift,force,*d.qpos,gap,force_z,attached])
    return np.array(rows)


def false_empty(signal):
    faulty = signal.copy()
    mask = (np.arange(len(signal))>=lift_bench.UP) & (np.arange(len(signal))<PAUSE)
    faulty[mask & (signal[:,0]<.015*9.81),0] = 0.
    return faulty


def evaluate(job,trace):
    if not np.isfinite(trace).all():
        raise ValueError("non-finite trace")
    z = trace[:,:-3]
    result = lift_bench.evaluate(job[:-1],z)
    pad_height = float((z[PAUSE-1,14]-z[PRE-1,14])*1000) if job[-2] else 0.
    return dict(job=list(job),normal=result["nominal"],
                fault=lift_bench.decision(false_empty(z[:,:3]),"nominal"),
                co_lift=pad_height>=1.5,pad_height=pad_height,broken=bool(job[-1]!="free" and not trace[-1,-1]),
                max_tension=float(trace[:,-2].max()),physical=result["physical"],
                peak_N=result["peak_N"],shift_mm=result["shift_mm"],released=result["released"])


def stats(cases):
    out = dict(n=len(cases),physical=sum(c["physical"] for c in cases),
               co_lift=sum(c["co_lift"] for c in cases),broken=sum(c["broken"] for c in cases))
    for key in ("normal","fault"):
        out[key] = dict(correct=sum(c[key]["admit"] and c["job"][-2]==0 for c in cases),
                        wrong=sum(c[key]["admit"] and c["job"][-2]!=0 for c in cases))
    return out


def analyze(rows,split):
    if [tuple(job) for job,_ in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases = [evaluate(job,z) for job,z in rows]
    total = stats(cases)
    groups = {f"{mass}_{kind}":stats([c for c in cases if c["job"][-2:]==[mass,kind]])
              for mass in lift_bench.PADS for kind in LIMITS if mass or kind=="free"}
    passed = (total["physical"]==len(cases) and
              all(not total[k]["wrong"] and total[k]["correct"]>=.75*len(cases)/7 for k in ("normal","fault")))
    return dict(cases=cases,total=total,groups=groups,passed=passed)


write,store,load = lift_bench.write,lift_bench.store,lift_bench.load


def manifest(root):
    files = [Path(__file__),Path(lift_bench.__file__),root/"PROTOCOL.md",*sorted((root/"dev").glob("*.xz")),root/"dev/summary.json"]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def guard(root):
    if not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    if manifest(root)!=json.loads((root/"frozen.json").read_bytes()):
        raise ValueError("frozen inputs changed")


def store(path,job,trace):
    with lzma.open(path,"xb",preset=1) as out:
        out.write(json.dumps(job).encode()+b"\n"+trace.astype("<f8").tobytes())


def load(path):
    head,raw = lzma.decompress(path.read_bytes()).split(b"\n",1)
    return json.loads(head),np.frombuffer(raw,dtype="<f8").reshape(END,-1)


def run(root,split,collect):
    if split=="holdout":
        guard(root)
    folder = root/split
    if collect:
        folder.mkdir()
        for i,job in enumerate(jobs(split)):
            z = simulate(job)
            if job[-1]=="free" and not np.array_equal(z[:,:-3],lift_bench.simulate(job[:-1])):
                raise ValueError("free trajectory drift")
            store(folder/f"{i:03}.xz",job,z)
    result = analyze([load(p) for p in sorted(folder.glob("*.xz"))],split)
    path = folder/"summary.json"
    if collect:
        write(path,result)
        if split=="dev" and result["passed"]:
            write(root/"frozen.json",manifest(root))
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
