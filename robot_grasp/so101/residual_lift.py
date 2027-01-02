"""Reversible force-driven bilateral micro-lift and residual table reaction."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path("experiments/residual_lift")
SEEDS = {"dev":range(10701000,10701004),"holdout":range(10702000,10702012)}
ITEMS = {"dev":[(36,38,42,2),(40,36,44,6)],
         "holdout":[(34,38,40,2),(36,36,42,3),(38,38,43,4),(40,40,45,5),(42,38,46,6)]}
PADS = (0,6,12)
STREAMS = ("nominal","plus","minus","missing")
DT = .001
PRE, CLOSE, UP, PAUSE, DOWN, OPEN, END = 150,400,600,750,950,1150,1350


def jobs(split):
    return [(s,*dims,p) for s in SEEDS[split] for dims in ITEMS[split] for p in PADS]


def model(job):
    seed,w,l,h,t,p = job
    w,l,h,t = np.array([w,l,h,t])/1000
    mass = float(np.random.default_rng(seed).uniform(.09,.12))
    z = t if p else 0.
    xml = []
    def item(name,bottom,top,kg):
        xml.append(f'<body name="{name}" pos="0 0 {(bottom+top)/2}"><freejoint/>'
                   f'<geom name="{name}" type="box" size="{w/2} {l/2} {(top-bottom)/2}" '
                   f'mass="{kg}" friction=".5 .001 .0001"/></body>')
    item("target",z,h,mass-p/1000)
    if p:
        item("pad",0,z,p/1000)
    # Base motion is prescribed by a slide servo. Fingers remain force driven.
    xml.append('<body name="carriage"><joint name="vertical" type="slide" axis="0 0 1"/>'
               '<inertial mass=".05" pos="0 0 0" diaginertia=".0001 .0001 .0001"/>')
    for name,sign in (("left",-1),("right",1)):
        xml.append(f'<body name="{name}" pos="{sign*(w/2+.0046)} 0 .022">'
                   f'<joint type="slide" axis="{-sign} 0 0" damping="3"/>'
                   f'<geom name="{name}" type="box" size=".004 .009 .008" mass=".015" '
                   'friction="1.2 .001 .0001"/></body>')
    xml.append('</body>')
    return mj.MjModel.from_xml_string('<mujoco><option timestep=".001" integrator="implicitfast" '
        'cone="elliptic" iterations="80" noslip_iterations="5"/><default><geom solref=".004 1" '
        'solimp=".97 .999 .0001"/></default><worldbody><geom name="table" type="plane" size=".2 .2 .01"/>'
        +"".join(xml)+'</worldbody><actuator><position joint="vertical" kp="20000" kv="80"/>'
        '</actuator></mujoco>')


def ramp(u):
    return .5-.5*np.cos(np.pi*min(1.,max(0.,u)))


def command(i):
    lift = .003*(ramp((i-CLOSE)/(UP-CLOSE))-ramp((i-PAUSE)/(DOWN-PAUSE)))
    force = .95*(ramp((i-PRE)/160)-ramp((i-DOWN)/120))
    return lift,force


def simulate(job):
    m = model(job)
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
        mj.mj_step(m,d)
        loads = np.zeros(3)
        for j in range(d.ncon):
            mj.mj_contactForce(m,d,j,wrench)
            for geom in d.contact[j].geom:
                if geom in ids:
                    loads[ids[geom]] += wrench[0]
        rows.append([*loads,lift,force,*d.qpos])
    return np.array(rows)


def decision(signal,stream):
    if stream not in STREAMS:
        raise ValueError(stream)
    if stream=="missing" or signal.shape!=(END,3) or not np.isfinite(signal).all():
        return dict(valid=False,admit=False,residual=None)
    bias = {"nominal":0,"plus":1,"minus":-1}[stream]
    table = np.rint(2*(signal[:,0]*1000/9.81+bias))*.5
    fingers = np.rint(signal[:,1:3]*100)
    before = np.median(table[PRE-60:PRE])
    residual = np.median(table[PAUSE-60:PAUSE])
    forces = fingers[PAUSE-60:PAUSE]
    stable = np.mean(np.all((forces>=60)&(forces<=125),axis=1))>=.90
    valid = bool(stable and before>=70 and before-residual>=60)
    return dict(valid=valid,admit=bool(valid and abs(residual)<3),residual=float(residual))


def evaluate(job,z):
    if z.shape!=(END,22 if job[-1] else 15) or not np.isfinite(z).all():
        raise ValueError("trace drift")
    start = z[PRE-1,5:8]
    high = float((z[PAUSE-1,7]-start[2])*1000)
    pad = float((z[:,14].max()-z[PRE-1,14])*1000) if job[-1] else 0.
    shift = float(np.linalg.norm(z[-1,5:8]-start)*1000)
    tilt = float(np.degrees(np.arccos(np.clip(1-2*(z[-1,9]**2+z[-1,10]**2),-1,1))))
    peak = float(z[:,1:3].max())
    released = bool(np.max(z[-50:,1:3])<.001 and np.max(z[-1,-2:])<.0004)
    physical = 1.5<=high<=4 and pad<=.5 and shift<=1 and tilt<=2 and peak<=1.5 and released
    return dict(job=list(job),height_mm=high,pad_mm=pad,shift_mm=shift,tilt_deg=tilt,peak_N=peak,
                released=released,physical=physical,**{s:decision(z[:,:3],s) for s in STREAMS})


def stats(cases):
    out = dict(n=len(cases),executed=sum(c["physical"] for c in cases))
    for s in STREAMS:
        out[s] = {}
        for key in ("valid","admit","reject_all"):
            right = sum(c[s].get(key,False) and c["job"][-1]==0 for c in cases)
            wrong = sum(c[s].get(key,False) and c["job"][-1]!=0 for c in cases)
            out[s][key] = dict(correct=right,wrong=wrong,reject=len(cases)-right-wrong)
    return out


def analyze(rows,split):
    if [tuple(job) for job,_ in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases = [evaluate(job,z) for job,z in rows]
    total = stats(cases)
    passed = (total["executed"]==len(cases)
              and all(not total[s]["admit"]["wrong"] and
                      total[s]["admit"]["correct"]>=len(cases)/4 for s in STREAMS[:-1])
              and total["missing"]["admit"]["reject"]==len(cases))
    def group(i):
        return {str(k):stats([c for c in cases if c["job"][i]==k])
                for k in sorted({c["job"][i] for c in cases})}
    return dict(cases=cases,total=total,pad=group(-1),seeds=group(0),passed=passed)


def write(path,data):
    with path.open("x",encoding="utf8",newline="\n") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")


def manifest(root):
    files = [Path(__file__),root/"PROTOCOL.md",*sorted((root/"dev").glob("*.xz")),root/"dev/summary.json"]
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
            store(folder/f"{i:03}.xz",job,simulate(job))
    result = analyze([load(p) for p in sorted(folder.glob("*.xz"))],split)
    path = folder/"summary.json"
    if collect:
        write(path,result)
        if split=="dev" and result["passed"]:
            write(root/"frozen.json",manifest(root))
    elif json.loads(path.read_bytes())!=result:
        raise ValueError("replay drift")
    print(split,result["total"]["executed"],result["total"]["nominal"],result["passed"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["collect","verify"])
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--split",choices=SEEDS,default="dev")
    args = parser.parse_args()
    run(args.root,args.split,args.action=="collect")
