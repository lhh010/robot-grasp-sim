"""Bounded re-observation when fused contact geometry lacks current support."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import edge_independent as a

e,live,p,s,r = a.e,a.live,a.p,a.s,a.r
vision = a.vision
DIMS = {"dev": ((32,32,30),(48,48,46)),
        "holdout": ((30,30,26),(37,37,32),(43,43,39),(50,50,51),(54,54,56))}
SEEDS = {"dev":range(6181000,6181005),"holdout":range(6180100,6180112)}
HIDDEN = ("hidden_xy2_all","hidden_xy2_four")
ROOT = Path("experiments/fresh_contact")


def required_region(fused):
    fg = r.valid(fused) & (vision.CAM[2]-fused>.005)
    padded = np.pad(fg,2)
    return np.logical_or.reduce([padded[i:i+fg.shape[0],j:j+fg.shape[1]]
                                 for i in range(5) for j in range(5)])


def fresh(plan,current):
    if plan["candidate"] is None:
        return None,"missing_proposal"
    required = required_region(plan["image"][r.ROI])
    if not required.any() or not r.valid(current[r.ROI])[required].all():
        return None,"stale_geometry"
    # A silhouette fully supported by the current sensor values is re-estimated
    # from that frame. Only unmeasured background outside its guard is filled.
    image = np.where(r.valid(current),current,vision.CAM[2]).astype("<f4")
    if r.valid(current[r.ROI]).all():
        return dict(plan,image=image),"complete"
    candidate = e.proposal(image)
    if candidate is None:
        return None,"current_reject"
    return dict(candidate=candidate,frame=plan["frame"],image=image),"supported"


def retry(image):
    if not r.valid(image[r.ROI]).all():
        return dict(candidate=None,image=image,frame=3)
    return dict(candidate=e.proposal(image),image=image,frame=3)


def assessment(plan,reference):
    cand = plan["candidate"] if plan else None
    data = live.divergence(cand,reference)
    return dict(**data,accepted=cand is not None,
                height_m=abs(cand["tcp_z_guess_m"]-reference["tcp_z_guess_m"])
                if cand and reference else None)


def step(model,data,renderer,n=17):
    mj.mj_step(model,data,nstep=n)
    mj.mj_forward(model,data)
    return live.render(data,renderer)


def frame(image,data):
    return dict(depth=a.encode(image),qpos=data.qpos.tolist(),qvel=data.qvel.tolist())


def execute(trial,obs,key,plan,exposure,policies):
    inp = dict(obs,candidate=plan["candidate"],observation=vision.propose(plan["image"]),
               depth_sha256=a.sha(plan["image"]),qpos=exposure["qpos"],qvel=exposure["qvel"])
    arm = p.run_arm(trial,inp,physics={key:s.PHYSICS[key]},grips=policies)
    return dict(input=inp,arms={"so101":arm},physics=key)


def static_case(item,seed,i,key,case,model,data,renderer,trial,*,blocked=False):
    obs,exposures,_ = live.observe(item,seed,i,case,model,data,renderer)
    frames,clean = a.frames_of(obs,exposures,case,i)
    _,old = a.observe_plan(frames)
    j = old["frame"]
    now,reason = fresh(old,frames[j])
    original_ref = e.proposal(clean[j])
    if now is None:
        image = step(model,data,renderer,17*(4-len(exposures)))
        extra = frame(image,data)
        observed = r.masked(image,"permanent",3,None) if case=="permanent" or blocked else image
        final = retry(observed)
        reference = e.proposal(image)
        state = extra
    else:
        extra = None
        final,reference,state = now,original_ref,exposures[j]
    result = execute(trial,obs,key,final,state,live.POLICIES)
    return dict(case=case,frames=exposures,extra=extra,reason=reason,wait_ms=34*final["frame"],
                old=assessment(old,original_ref),fresh=assessment(now,original_ref),
                final=assessment(final,reference),result=result)


def shifted_case(item,seed,key,model,data,renderer,trial):
    # Independent reset, same placement command and 800-step initial dwell.
    mj.mj_resetData(model,data)
    xy,yaw = vision.pose(seed)
    data.qpos[:] = [*xy,item.dimensions_mm[2]/2000+.002,*p.pick.bench.quat(yaw)]
    mj.mj_forward(model,data)
    first = step(model,data,renderer,800)
    base = frame(first,data)
    data.qpos[0] += .002
    mj.mj_forward(model,data)
    moved = step(model,data,renderer)
    after = frame(moved,data)
    restored = step(model,data,renderer,34)
    final = frame(restored,data)
    report = stress(first,moved,restored)
    plan = retry(restored)
    obs = dict(seed=seed,shape=item.shape,dimensions_mm=item.dimensions_mm,identity=item.key)
    result = execute(trial,obs,key,plan,final,("boost100",))
    return dict(base=base,moved=after,restored=final,report=report,result=result)

def stress(first,moved,restored):
    truth = (e.proposal(first),e.proposal(moved))
    final_ref = e.proposal(restored)
    results = {}
    for case in HIDDEN:
        mask1,mask2 = a.stress_masks(first,moved,case)
        start = np.where(mask1,first,0.).astype("<f4")
        for idx,current in enumerate((first,moved)):
            last = np.where(mask2,current,0.).astype("<f4")
            _,old = a.observe_plan([start,last,last])
            now,reason = fresh(old,last)
            if now is not None:
                raise ValueError("unexpected support through hidden displacement")
            restored_plan = retry(restored if idx else first)
            name = case+("_moved" if idx else "_stationary")
            results[name] = dict(reason=reason,old=assessment(old,truth[idx]),
                fresh=assessment(now,truth[idx]),persistent=assessment(retry(last),truth[idx]),
                restored=assessment(restored_plan,final_ref if idx else truth[0]))
    return results


def block(job):
    split,shape,i,j,out = job
    item = vision.Fixture(f"{split}_{i}",shape,DIMS[split][i])
    trial = live.Trial("so101",item)
    trial.models = s.frozen()
    rows = []
    for key in s.PHYSICS:
        model,data = live.begin(item,key)
        with mj.Renderer(model,height=vision.PIXELS,width=vision.PIXELS) as renderer:
            for seed in SEEDS[split][j:j+2]:
                case = live.CASES[(i+SEEDS[split].index(seed))%len(live.CASES)]
                row = static_case(item,seed,i,key,case,model,data,renderer,trial)
                if key==next(iter(s.PHYSICS)):
                    row["stress"] = shifted_case(item,seed,key,model,data,renderer,trial)
                rows.append(row)
    raw = json.dumps(rows,allow_nan=False,sort_keys=True,separators=(",",":")).encode()
    (out/shape/f"{item.key}-{j:02}.json.gz").write_bytes(gzip.compress(raw,mtime=0))


def collect(split,out,workers):
    for shape in s.SHAPES:
        (out/shape).mkdir(parents=True,exist_ok=True)
    jobs = [(split,shape,i,j,out) for i in range(len(DIMS[split]))
            for j in range(0,len(SEEDS[split]),2) for shape in s.SHAPES]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def verify_state(result,plan,state):
    obs = result["input"]
    if (not a.same_plan_fields(obs["candidate"],plan["candidate"],a.SPAN_FIELDS)
            or obs["depth_sha256"]!=a.sha(plan["image"])
            or obs["qpos"]!=state["qpos"] or obs["qvel"]!=state["qvel"]
            or not a.q.matches_archive(vision.propose(plan["image"]),obs["observation"])):
        raise ValueError("incorrect decision state")
    if (plan["candidate"] is None)!=(result["arms"]["so101"]["status"]=="no_candidate"):
        raise ValueError("preflight mismatch")


def verify_vision(row,split,*,blocked=False):
    result = row["result"]
    obs = result["input"]
    idx = int(obs["identity"].split("_")[-1])
    assigned = (row["case"] if split is None else
                live.CASES[(idx+SEEDS[split].index(obs["seed"]))%len(live.CASES)])
    if assigned not in live.CASES or row["case"]!=assigned:
        raise ValueError("wrong depth sequence")
    frames,clean = a.frames_of(obs,row["frames"],assigned,idx)
    _,old = a.observe_plan(frames)
    j = old["frame"]
    current,reason = fresh(old,frames[j])
    ref = e.proposal(clean[j])
    if (assessment(old,ref)!=row["old"] or assessment(current,ref)!=row["fresh"]
            or reason!=row["reason"] or (current is None)!=(row["extra"] is not None)):
        raise ValueError("changed gate")
    if current is None:
        state = row["extra"]
        image = a.decode(state["depth"])
        current = retry(r.masked(image,"permanent",3,None) if assigned=="permanent" or blocked else image)
        ref = e.proposal(image)
    else:
        state = row["frames"][j]
    verify_state(result,current,state)
    if row["wait_ms"]!=34*current["frame"] or assessment(current,ref)!=row["final"]:
        raise ValueError("incorrect recovery score")


def verify_stress(row):
    shifted = row["stress"]
    images = [a.decode(shifted[k]["depth"]) for k in ("base","moved","restored")]
    if stress(*images)!=shifted["report"]:
        raise ValueError("stress replay mismatch")
    result = shifted["result"]
    verify_state(result,retry(images[2]),shifted["restored"])
    if (result["physics"]!=row["result"]["physics"]
            or any(result["input"][k]!=row["result"]["input"][k]
                   for k in ("identity","seed","dimensions_mm","shape"))):
        raise ValueError("wrong motion assignment")
    run = result["arms"]["so101"]["values"].get(result["physics"],[None])[0]
    if run and (run["mode"],run["switch"],run["high_steps"])!=("boost100",50,1850):
        raise ValueError("wrong motion control")
    return p.flags(run)


def validate(rows,split,shape):
    models = s.frozen()
    expected = {(f"{split}_{i}",seed):dims for i,dims in enumerate(DIMS[split]) for seed in SEEDS[split]}
    light = next(iter(s.PHYSICS))
    for key,setting in s.PHYSICS.items():
        subset = [x["result"] for x in rows if x["result"]["physics"]==key]
        p.validate_pairs(subset,expected,arms=("so101",),physics={key:setting},grips=(.60,.60),shape=shape)
    moved = [x["stress"]["result"] for x in rows if "stress" in x]
    p.validate_pairs(moved,expected,arms=("so101",),physics={light:s.PHYSICS[light]},grips=(.60,),shape=shape)
    records = []
    for row in rows:
        result = row["result"]
        obs = result["input"]
        key = result["physics"]
        if (obs["shape"]!=shape or key not in s.PHYSICS or ("stress" in row)!=(key==light)):
            raise ValueError("missing or incorrect assignment")
        verify_vision(row,split)
        actions = list(map(a.q.b.metrics,live.verify_runs(result,models)))
        rec = {k:row[k] for k in ("case","reason","old","fresh","final","wait_ms")}
        rec.update(identity=obs["identity"],seed=obs["seed"],physics=key,actions=actions,
                   accepted={k:row[k]["accepted"] for k in ("old","fresh","final")},
                   false_accept=row["final"]["false_accept"])
        if key==light:
            rec.update(moved=verify_stress(row),stress=row["stress"]["report"])
        records.append(rec)
    return records

def describe(records):
    summary = live.describe(records,("old","fresh","final"))
    summary["extra"] = sum(r["wait_ms"]==102 for r in records)
    summary["height_over_mm"] = sum((r["final"]["height_m"] or 0.)>.001 for r in records)
    return summary


def summarize(folder,split):
    report = {}
    movement = []
    for shape in s.SHAPES:
        records = validate(p.cal.load(folder/shape),split,shape)
        moving = [x for x in records if "stress" in x]
        movement.extend(moving)
        pressure = {}
        for case in moving[0]["stress"]:
            pressure[case] = {}
            for mode in ("old","fresh","persistent","restored"):
                outcomes = [v["stress"][case][mode] for v in moving]
                pressure[case][mode] = dict(n=len(outcomes),accepted=sum(z["accepted"] for z in outcomes),
                    false_accept=sum(z["false_accept"] for z in outcomes),
                    height_over_mm=sum((z["height_m"] or 0.)>.001 for z in outcomes))
        report[shape] = dict(all=describe(records),by_case={
            k:describe([x for x in records if x["case"]==k]) for k in live.CASES},
            motion_physics={k:sum(x["moved"][k] for x in moving) for k in p.flags(None)},
            stress=pressure,records=records)
    delta = []
    for seed in SEEDS[split]:
        plans = [r["stress"]["hidden_xy2_four_moved"] for r in movement if r["seed"]==seed]
        delta.append(np.mean([int(x["fresh"]["false_accept"])-int(x["old"]["false_accept"]) for x in plans]))
    indices = np.random.default_rng(6181).integers(len(delta),size=(10000,len(delta)))
    return dict(shapes=report,model_sha256=s.DIGEST,false_accept_delta=float(np.mean(delta)),
                interval=np.quantile(np.array(delta)[indices].mean(axis=1),[.025,.975]).tolist())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=DIMS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--collect",action="store_true")
    group.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.collect:
        collect(args.split,args.out,args.workers)
    live.m.write(args.out/"summary.json",summarize(args.read or args.out,args.split))
