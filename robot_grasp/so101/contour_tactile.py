"""Independent physical replication of contour alignment and multiframe tactile control."""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import square_yaw as q

s,p,m = q.s,q.p,q.s.m
DIMS = {"dev": ((33,33,28),(45,45,44)),
        "holdout": ((31,31,26),(36,36,33),(43,43,42),(49,49,50),(55,55,58))}
SEEDS = {"dev":range(6131000,6131004),"holdout":range(6130100,6130112)}
ROOT = Path("experiments/contour_tactile")


def original_input(obs,depth):
    original = q.vision.propose(depth)
    return dict(obs,observation=original,candidate=q.selected(original)[1])


def block(job):
    split,i,j,shape,out = job
    item = q.vision.Fixture(f"{split}_{i}",shape,DIMS[split][i])
    scene = q.vision.scene(item)
    p.pick.physics(scene,scene.geom("desk").id,scene.geom("shape").id)
    data = q.mj.MjData(scene)
    trial = q.b.Trial("so101",item)
    rows = []
    with q.mj.Renderer(scene,height=q.vision.PIXELS,width=q.vision.PIXELS) as renderer:
        for seed in SEEDS[split][j:j+2]:
            obs,depth = p.pick.observed_fixture(item,seed,scene,data,renderer,return_depth=True)
            proposal,info = q.contour_plan(depth,obs["observation"])
            inp = dict(obs,shape=shape,observation=proposal,candidate=q.selected(proposal)[1])
            arm = p.run_arm(trial,inp,physics=s.PHYSICS,grips=m.MODES)
            axis = None
            if obs["candidate"]!=inp["candidate"]:
                axis = p.run_arm(q.b.Trial("so101",item),obs,physics=s.PHYSICS,grips=("boost100",))
            rows.append(dict(input=inp,arms={"so101":arm},axis=axis,fit=info,
                             depth=base64.b64encode(depth.tobytes()).decode()))
    raw = json.dumps(rows,allow_nan=False,sort_keys=True,separators=(",",":")).encode()
    (out/shape/f"{item.key}-{j:02}.json.gz").write_bytes(gzip.compress(raw,mtime=0))


def collect(split,out,workers):
    s.frozen()
    for shape in s.SHAPES:
        (out/shape).mkdir(exist_ok=True,parents=True)
    jobs = [(split,i,j,shape,out) for i in range(len(DIMS[split]))
            for j in range(0,len(SEEDS[split]),2) for shape in s.SHAPES]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def validate(rows,split,shape):
    m.validate(rows,split,dims=DIMS,seeds=SEEDS,physics=s.PHYSICS,shape=shape)
    expected = {(f"{split}_{i}",seed):dims for i,dims in enumerate(DIMS[split]) for seed in SEEDS[split]}
    baseline = []
    for row in rows:
        obs,arm = row["input"],row["arms"]["so101"]
        raw = base64.b64decode(row["depth"],validate=True)
        if hashlib.sha256(raw).hexdigest()!=obs["depth_sha256"] or obs["shape"]!=shape:
            raise ValueError("depth or shape mismatch")
        depth = np.frombuffer(raw,dtype="<f4").reshape(q.vision.PIXELS,q.vision.PIXELS)
        old = original_input(obs,depth)
        new,info = q.contour_plan(depth,old["observation"])
        if (not q.matches_archive(new,obs["observation"]) or not q.matches_archive(info,row["fit"])
                or q.selected(new)[1]!=obs["candidate"]):
            raise ValueError("invalid depth proposal")
        if (row["axis"] is None)!=(old["candidate"]==obs["candidate"]):
            raise ValueError("invalid trajectory reuse")
        axis = row["axis"]
        if axis is None:
            axis = dict(arm,values={k:[v[1]] for k,v in arm["values"].items()})
        for k,v in axis["values"].items():
            r, = v
            if (r["mode"],r["high_steps"],r["switch"])!=("boost100",1850,50):
                raise ValueError("wrong baseline")
            if k in arm["values"] and r["initial"]!=arm["values"][k][1]["initial"]:
                raise ValueError("mismatched reset")
        baseline.append(dict(input=old,arms={"so101":axis}))
    p.validate_pairs(baseline,expected,arms=("so101",),physics=s.PHYSICS,grips=(.60,),shape=shape)
    return baseline


def geometry(rows,old,split):
    changes = {}
    diff = {seed:[] for seed in SEEDS[split]}
    totals = {"axis":{},"aligned":{}}
    executions = 0
    for row,base in zip(rows,old):
        for k in s.PHYSICS:
            a = base["arms"]["so101"]["values"].get(k,[None])[0]
            z = row["arms"]["so101"]["values"].get(k,[None]*3)[1]
            executions += 3*int(z is not None)+int(a is not None and row["axis"] is not None)
            left,right = p.flags(a),p.flags(z)
            for name,flags in zip(totals,(left,right)):
                for key,value in flags.items():
                    totals[name][key] = totals[name].get(key,0)+int(value)
            for key in left:
                pair = changes.setdefault(key,dict(new=0,removed=0))
                pair["new"] += int(right[key] and not left[key])
                pair["removed"] += int(left[key] and not right[key])
            diff[row["input"]["seed"]].append(int(right["strict"])-int(left["strict"]))
    delta = np.array([np.mean(v) for v in diff.values()])
    ix = np.random.default_rng(6131).integers(len(delta),size=(10000,len(delta)))
    return dict(totals=totals,executions=executions,changes=changes,delta=float(delta.mean()),
                reused_scenes=sum(r["axis"] is None for r in rows),
                interval=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())


def online(rows,models):
    from robot_grasp.so101.multiframe_online import OnlineTrial
    verified = {}
    for row in rows:
        if row["arms"]["so101"]["status"]!="admitted":
            continue
        for case in m.cases([row],s.PHYSICS):
            choices = m.policies(case,models)["combined"]
            for action in map(int,np.unique(choices)):
                if action in verified:
                    continue
                obs,key = row["input"],case["physics"]
                item = q.vision.Fixture(obs["identity"],obs["shape"],tuple(obs["dimensions_mm"]))
                trial = OnlineTrial("so101",item)
                trial.models,trial.index = models,int(np.flatnonzero(choices==action)[0])
                arm = p.run_arm(trial,obs,physics={key:s.PHYSICS[key]},grips=("combined",))
                ref = row["arms"]["so101"]
                actual = arm["values"][key][0]
                expected = ref["values"][key][action]
                fixed = dict(actual,mode=expected["mode"],decision=[])
                if arm["path_hash"]!=ref["path_hash"] or json.loads(json.dumps(fixed))!=expected:
                    raise ValueError("online execution differs from replay")
                verified[action] = dict(seed=obs["seed"],identity=obs["identity"],physics=key,
                    draw=trial.index,action=m.MODES[action],trace=trial.history,
                    trajectory=actual["result"]["trajectory_sha256"])
            if len(verified)==3:
                return list(verified.values())
    return list(verified.values())


def evaluate(folder,split,audit=False):
    models = s.frozen()
    results,checks = {},{}
    for shape in s.SHAPES:
        rows = p.cal.load(folder/shape)
        base = validate(rows,split,shape)
        results[shape] = dict(geometry=geometry(rows,base,split),
            tactile=m.summarize(list(m.cases(rows,s.PHYSICS)),models,s.PHYSICS))
        if audit:
            checks[shape] = online(rows,models)
    return dict(model_sha256=s.DIGEST,shapes=results),checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=DIMS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--collect",action="store_true")
    group.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--online",action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.collect:
        collect(args.split,args.out,args.workers)
    result,checks = evaluate(args.read or args.out,args.split,args.online)
    m.write(args.out/"summary.json",result)
    if args.online:
        m.write(args.out/"parity.json",checks)


if __name__=="__main__":
    main()
