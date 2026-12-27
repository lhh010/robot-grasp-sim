"""Headless online depth recovery, plan gate, tactile feedback and full release."""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import depth_recovery as recovery
from robot_grasp.so101.multiframe_online import OnlineTrial

q = recovery.q
p,s,m = q.p,q.s,q.s.m
vision = q.vision
DIMS = {"dev": ((34,34,30),(46,46,45)),
        "holdout": ((30,30,27),(37,37,34),(44,44,40),(50,50,52),(56,56,59))}
SEEDS = {"dev":range(6151000,6151005),"holdout":range(6150100,6150112)}
CASES = ("clean","transient","strips","sparse","permanent")
POLICIES = ("boost100","combined")
ROOT = Path("experiments/live_recovery")


class Trial(OnlineTrial):
    def measure_grip(self,obs,paths,mode):
        if mode=="boost100":
            return q.b.Trial.measure_grip(self,obs,paths,mode)
        self.index = 0
        return super().measure_grip(obs,paths,mode)


def render(data,renderer):
    renderer.update_scene(data,camera="overhead")
    renderer.enable_depth_rendering()
    try:
        return renderer.render().astype("<f4",copy=True)
    finally:
        renderer.disable_depth_rendering()


def begin(item,physics):
    model = vision.scene(item)
    desk,geom = model.geom("desk").id,model.geom("shape").id
    p.pick.physics(model,desk,geom)
    mass,mu = s.PHYSICS[physics]
    body = model.geom_bodyid[geom]
    model.body_inertia[body] *= mass/model.body_mass[body]
    model.body_mass[body] = mass
    model.geom_friction[desk,0] = 1.6
    model.geom_friction[geom,0] = mu
    data = mj.MjData(model)
    mj.mj_setConst(model,data)
    return model,data


def rng_for(seed,i):
    return np.random.default_rng([6150,seed,i])


def observe(item,seed,i,case,model,data,renderer):
    mj.mj_resetData(model,data)
    xy,yaw = vision.pose(seed)
    data.qpos[:] = [*xy,item.dimensions_mm[2]/2000+.002,*p.pick.bench.quat(yaw)]
    mj.mj_forward(model,data)
    mj.mj_step(model,data,nstep=800)
    rng = rng_for(seed,i)
    observers = {mode:recovery.Observer(mode) for mode in recovery.MODES}
    fusion = observers["fusion"]
    exposures = []
    obs = None
    for frame in range(3):
        if frame:
            mj.mj_step(model,data,nstep=17)
        mj.mj_forward(model,data)
        clean = render(data,renderer)
        image = recovery.masked(clean,case,frame,rng)
        exposures.append(dict(step=800+17*frame,depth=base64.b64encode(clean.tobytes()).decode(),
                              masked_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                              qpos=data.qpos.tolist(),qvel=data.qvel.tolist()))
        for observer in observers.values():
            if not observer.finished:
                observer.observe(image)
        if fusion.finished and obs is None:
            obs = dict(identity=item.key,shape=item.shape,seed=seed,dimensions_mm=item.dimensions_mm,
                       qpos=data.qpos.tolist(),qvel=data.qvel.tolist(),candidate=fusion.candidate,
                       depth_sha256=hashlib.sha256(fusion.image.tobytes()).hexdigest(),
                       observation=vision.propose(fusion.image))
        if all(o.finished for o in observers.values()):
            break
    return obs,exposures,{k:v.history for k,v in observers.items()}


def block(job):
    split,shape,i,j,out = job
    item = vision.Fixture(f"{split}_{i}",shape,DIMS[split][i])
    trial = Trial("so101",item)
    trial.models = s.frozen()
    rows = []
    for key,setting in s.PHYSICS.items():
        model,data = begin(item,key)
        with mj.Renderer(model,height=vision.PIXELS,width=vision.PIXELS) as renderer:
            for seed in SEEDS[split][j:j+2]:
                case = CASES[(i+SEEDS[split].index(seed))%len(CASES)]
                obs,exposures,hist = observe(item,seed,i,case,model,data,renderer)
                arm = p.run_arm(trial,obs,physics={key:setting},grips=POLICIES)
                rows.append(dict(input=obs,arms={"so101":arm},physics=key,case=case,
                                 exposures=exposures,history=hist))
    raw = json.dumps(rows,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    (out/shape/f"{item.key}-{j:02}.json.gz").write_bytes(gzip.compress(raw,mtime=0))


def collect(split,out,workers):
    for shape in s.SHAPES:
        (out/shape).mkdir(parents=True,exist_ok=True)
    jobs = [(split,shape,i,j,out) for i in range(len(DIMS[split]))
            for j in range(0,len(SEEDS[split]),2) for shape in s.SHAPES]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def divergence(a,b):
    if a is None:
        return dict(false_accept=False)
    if b is None:
        return dict(false_accept=True)
    xy = float(np.linalg.norm(np.asarray(a["xy_m"])-b["xy_m"]))
    width = abs(a["requested_open_m"]-b["requested_open_m"])
    angle = vision.heading_error(a["yaw_deg"],b["yaw_deg"])
    return dict(false_accept=bool(xy>.001 or width>.002 or angle>2.),
                center_m=xy,width_m=width,yaw_deg=angle)


def verify_frames(row,split):
    obs = row["input"]
    seed = obs["seed"]
    i = int(obs["identity"].split("_")[-1])
    if row["case"]!=CASES[(i+SEEDS[split].index(seed))%len(CASES)]:
        raise ValueError("invalid mask assignment")
    rng = rng_for(seed,i)
    modes = {k:recovery.Observer(k) for k in recovery.MODES}
    fusion = modes["fusion"]
    ref = None
    for j,frame in enumerate(row["exposures"]):
        if frame["step"]!=800+17*j or all(o.finished for o in modes.values()):
            raise ValueError("invalid frame time")
        clean = recovery.decode(frame)
        image = recovery.masked(clean,row["case"],j,rng)
        if hashlib.sha256(image.tobytes()).hexdigest()!=frame["masked_sha256"]:
            raise ValueError("unexpected depth mask")
        pending = not fusion.finished
        for o in modes.values():
            if not o.finished:
                o.observe(image)
        if pending and fusion.finished:
            if obs["qpos"]!=frame["qpos"] or obs["qvel"]!=frame["qvel"]:
                raise ValueError("execution not based on decision state")
            original = vision.propose(clean)
            ref = q.selected(q.contour_plan(clean,original)[0])[1]
    if not all(o.finished and o.history==row["history"][k] for k,o in modes.items()):
        raise ValueError("incomplete or changed history")
    if (fusion.candidate!=obs["candidate"]
            or hashlib.sha256(fusion.image.tobytes()).hexdigest()!=obs["depth_sha256"]
            or not q.matches_archive(vision.propose(fusion.image),obs["observation"])):
        raise ValueError("invalid recovered depth")
    return dict(**divergence(fusion.candidate,ref),wait_ms=34*(len(fusion.history)-1),
                accepted={k:o.candidate is not None for k,o in modes.items()})


def verify_runs(row,models):
    obs = row["input"]
    arm = row["arms"]["so101"]
    if (obs["candidate"] is None)!=(arm["status"]=="no_candidate"):
        raise ValueError("invalid gate")
    if not arm["values"]:
        return [None,None]
    fixed,learned = arm["values"][row["physics"]]
    if (fixed["switch"],fixed["high_steps"],fixed["mode"])!=(50,1850,"boost100"):
        raise ValueError("wrong fixed control")
    if fixed["prefixes"]["50"]!=learned["prefixes"]["50"] or fixed["samples"][:5]!=learned["samples"][:5]:
        raise ValueError("initial tactile windows differ")
    # When an early boost was issued, later samples cannot affect that choice.
    early,enough,_,_,x = next(m.draws(obs,learned["samples"]))
    model = models["combined"]
    switch = 50 if early or model["gate"] is None else (
        90 if not enough or m.risk(dict(x=x[None,:]),"combined",model)[0]>=model["gate"] else None)
    if (learned["mode"]!="combined" or learned["switch"]!=switch
            or learned["high_steps"]!=(1900-switch if switch else 0)
            or [t["step"] for t in learned["decision"]]!=([50] if switch==50 else [50,90])):
        raise ValueError("wrong online decision")
    if switch==50 and fixed["result"]!=learned["result"]:
        raise ValueError("identical actions changed physics")
    return fixed,learned


def validate(rows,split,shape):
    expected = {(f"{split}_{i}",seed):dims for i,dims in enumerate(DIMS[split]) for seed in SEEDS[split]}
    if any(r["input"]["shape"]!=shape or r["physics"] not in s.PHYSICS for r in rows):
        raise ValueError("unassigned scene")
    for key,setting in s.PHYSICS.items():
        subset = [r for r in rows if r["physics"]==key]
        p.validate_pairs(subset,expected,arms=("so101",),physics={key:setting},grips=(.60,.60),shape=shape)
    result = []
    models = s.frozen()
    for row in rows:
        data = verify_frames(row,split)
        runs = verify_runs(row,models)
        result.append(dict(**data,case=row["case"],seed=row["input"]["seed"],
                           identity=row["input"]["identity"],physics=row["physics"],
                           status=row["arms"]["so101"]["status"],
                           actions=[q.b.metrics(r) for r in runs]))
    return result

def describe(items,modes=recovery.MODES):
    totals = {}
    for idx,policy in enumerate(POLICIES):
        values = [r["actions"][idx] for r in items]
        loads = [v["normal_Ns"] for v in values if not v["reject"]]
        totals[policy] = {k:sum(int(v[k]) for v in values) for k in p.flags(None)}
        totals[policy]["mean_executed_Ns"] = float(np.mean(loads)) if loads else None
        totals[policy]["peak_N"] = max(v["peak_N"] for v in values)
    changes = [q.b.regression(r["actions"],1,0) for r in items]
    return dict(n=len(items),policies=totals,paired={k:sum(x[k] for x in changes) for k in changes[0]},
                visual={k:sum(r["accepted"][k] for r in items) for k in modes},
                false_accept=sum(r["false_accept"] for r in items),
                mean_wait_ms=float(np.mean([r["wait_ms"] for r in items])))


def summarize(folder,split):
    results = {}
    for shape in s.SHAPES:
        items = validate(p.cal.load(folder/shape),split,shape)
        rates = np.array([np.mean([r["actions"][1]["strict"] for r in items if r["seed"]==seed])
                          for seed in SEEDS[split]])
        ix = np.random.default_rng(6151).integers(len(rates),size=(10000,len(rates)))
        results[shape] = dict(all=describe(items),interval=np.quantile(rates[ix].mean(1),[.025,.975]).tolist(),
                              by_mask={k:describe([r for r in items if r["case"]==k]) for k in CASES},
                              records=items)
    return dict(shapes=results,model_sha256=s.DIGEST)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=DIMS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--collect",action="store_true")
    group.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.collect:
        collect(args.split,args.out,args.workers)
    m.write(args.out/"summary.json",summarize(args.read or args.out,args.split))
