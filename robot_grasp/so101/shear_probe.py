"""MuJoCo differential contact bench with free object and optional free pad."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path("experiments/shear_probe")
SEEDS = {"dev":range(10501000,10501004),"holdout":range(10502000,10502012)}
ITEMS = {"dev":[(36,38,40,2),(40,36,44,6)],
         "holdout":[(34,38,40,2),(36,36,41,3),(38,40,43,4),(40,38,44,5),(42,40,45,6)]}
KINDS = ("direct","slip","stick")
TIPS = ("push","upper","lower")
PRE, MOVE, HOLD, WINDOW = 600,800,200,80
STEPS = PRE+MOVE+HOLD


def jobs(split):
    return [(s,*item,k) for s in SEEDS[split] for item in ITEMS[split] for k in KINDS]


def bench(job):
    seed,w,l,h,t,kind = job
    mass = float(np.random.default_rng(seed).uniform(.09,.12))
    w,l,h,t = np.array([w,l,h,t])/1000
    pad = kind!="direct"
    bottom = t if pad else 0.
    solids = []

    def solid(name,low,high,kg):
        solids.append(f'<body name="{name}" pos="0 0 {(low+high)/2}"><freejoint/>'
                      f'<geom name="{name}" type="box" size="{w/2} {l/2} {(high-low)/2}" '
                      f'mass="{kg}"/></body>')

    solid("target",bottom,h,mass-.012*pad)
    contacts = ""
    if pad:
        solid("pad",0,t,.012)
        mu = .08 if kind=="slip" else .95
        contacts = f'<contact><pair geom1="pad" geom2="target" friction="{mu} {mu} .001 .0001 .0001" solref=".003 1"/></contact>'
    for name in TIPS:
        sign = -1 if name=="push" else 1
        z = .001 if name=="lower" else .015
        r = .00055 if name=="lower" else .002
        x = sign*(w/2+r+.0001)
        solids.append(f'<body name="{name}" pos="{x} 0 {z}">'
                      f'<joint type="slide" name="{name}" axis="1 0 0" damping=".15"/>'
                      f'<geom name="{name}" type="sphere" size="{r}" mass=".003" friction=".01 .001 .0001"/></body>')
    xml = ('<mujoco><option timestep=".0005" integrator="implicitfast" cone="elliptic" '
           'iterations="60" tolerance="1e-10"/><default><geom friction=".27 .001 .0001" '
           'solref=".003 1" solimp=".98 .999 .0001"/></default><worldbody>'
           '<geom name="table" type="plane" size=".2 .2 .01"/>'
           +"".join(solids)+"</worldbody>"+contacts+"</mujoco>")
    return mj.MjModel.from_xml_string(xml),mass


def simulate(job):
    m,mass = bench(job)
    d = mj.MjData(m)
    ids = {m.geom(k).id:i for i,k in enumerate((*TIPS,"table"))}
    target = m.geom("target").id
    force = np.empty(6)
    trace = []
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
    return dict(job=list(job),mass=mass,trace=trace)


def decide(tips):
    signal = np.asarray(tips)
    if signal.shape!=(STEPS,6) or not np.isfinite(signal).all():
        raise ValueError("invalid tactile trace")
    positions = np.rint(signal[:,:3]*20000)/20
    force = np.rint(signal[:,3:]*1000)
    before,after = slice(PRE-WINDOW,PRE),slice(-WINDOW,None)
    contact = all(np.all((force[s]>=3).mean(axis=0)>=.9) for s in (before,after))
    delta = np.median(positions[after],axis=0)-np.median(positions[before],axis=0)
    gap = abs(delta[1]-delta[2])
    valid = bool(contact and delta[1]>=1.5)
    return dict(contact=contact,upper=valid,both=bool(valid and gap<=.5),reject=False,
                upper_mm=float(delta[1]),lower_mm=float(delta[2]),gap_mm=float(gap))


def evaluate(row):
    z = np.array(row["trace"])
    pad = row["job"][-1]!="direct"
    if z.shape!=(STEPS,23 if pad else 16) or not np.isfinite(z).all():
        raise ValueError("bad physical trace")
    result = decide(z[:,:6])
    origin = z[PRE-1,9:12]
    shift = np.linalg.norm(z[:,9:12]-origin,axis=1)
    tilt = np.arccos(np.clip(1-2*(z[:,13]**2+z[:,14]**2),-1,1))
    load = z[PRE-WINDOW:PRE,7].mean()/9.81
    return dict(job=row["job"],**result,load_error_g=float(abs(load-row["mass"])*1000),
                peak_N=float(z[:,3:6].max()),max_shift_mm=float(shift.max()*1000),
                max_tilt_deg=float(np.degrees(tilt.max())),
                target_mm=float((z[-1,9]-origin[0])*1000),
                pad_mm=float((z[-1,16]-z[PRE-1,16])*1000) if pad else None,
                interface_g=float(z[PRE-WINDOW:PRE,8].mean()*1000/9.81))


def stats(cases):
    group = dict(n=len(cases),invalid=sum(not c["upper"] for c in cases))
    for key in ("upper","both","reject"):
        right = sum(c[key] and c["job"][-1]=="direct" for c in cases)
        wrong = sum(c[key] and c["job"][-1]!="direct" for c in cases)
        group[key] = dict(correct=right,wrong=wrong,reject=len(cases)-right-wrong)
    for key in ("peak_N","max_shift_mm","max_tilt_deg","load_error_g"):
        group[key] = max(c[key] for c in cases)
    return group


def analyze(rows,split):
    if [tuple(r["job"]) for r in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases = [evaluate(r) for r in rows]
    def group(index):
        return {str(k):stats([c for c in cases if c["job"][index]==k])
                for k in sorted({c["job"][index] for c in cases})}
    z = stats(cases)
    passed = (z["both"]["correct"]>=len(cases)/4 and not z["both"]["wrong"]
              and z["peak_N"]<=.95 and z["load_error_g"]<=5
              and z["max_shift_mm"]<=6 and z["max_tilt_deg"]<=5)
    return dict(cases=cases,total=z,seeds=group(0),thickness=group(4),support=group(-1),passed=passed)


def write(path,data):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,allow_nan=False,indent=2)
        f.write("\n")


def manifest(root):
    files = [Path(__file__),root/"PROTOCOL.md",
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
    print(split,result["total"],result["passed"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["collect","verify"])
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--split",choices=SEEDS,default="dev")
    args = parser.parse_args()
    run(args.root,args.split,args.action=="collect")
