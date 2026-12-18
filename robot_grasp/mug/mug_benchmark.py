"""Matched single-shot evaluations of depth-based mug policies."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import mujoco as mj
import numpy as np
from robot_grasp.household.household_learning import (CLASSES, classify, observe, proposals, reset_scene,
                                run, select_pose)
from robot_grasp.household.mug_grasp_samples import LoggedMug, MUG
from robot_grasp.mug.mug_policy import ROOT, sample, execute
from robot_grasp.vision.rgbd import HEIGHT, WIDTH
from robot_grasp.vision.vision_env import capture

TEST = [(970000+i if i<8 else 1680000+i-8,(.95,1.08)[i%2]) for i in range(24)]


def baseline(job):
    seed,scale = job
    with np.load(Path("experiments/household/household_model.npz")) as f:
        w = dict(f)
    env = LoggedMug(scale)
    reset_scene(env,MUG,seed,scale)
    with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
        obs = observe(capture(renderer,env,seed)[1])
    label,distance = classify(obs[2],w)
    name = CLASSES[label] if distance<=float(w["threshold"]) else "unknown"
    opts = proposals(obs)
    rows = []
    for learned in (False,True):
        pose = opts[select_pose(opts,w,learned)][0]
        env.prepare_log()
        result = run(env,MUG,seed,scale,pose,name,"risk")
        rows.append(dict(seed=seed,scale=scale,policy="learned" if learned else "geometry",
                         category=name,pose=pose.tolist(),lift=dict(env.lift_pairs),**result))
    return rows


def legacy(job):
    from robot_grasp.household.household import detect
    from robot_grasp.core.grasp import START
    seed,scale = job
    env = LoggedMug(scale)
    reset_scene(env,MUG,seed,scale)
    with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
        depth = capture(renderer,env,seed)[1]
    det = detect(depth,["mug"],lanes=[START[0]],half_width=.102)[0]
    pose = [det.x,det.y,0.,.024,0.]
    env.prepare_log()
    result = run(env,MUG,seed,scale,pose,"mug","plan")
    return [dict(seed=seed,scale=scale,policy="legacy",pose=pose,
                 lift=dict(env.lift_pairs),**result)]


def batch(fn,jobs,filename,workers=4):
    ROOT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for group in pool.map(fn,jobs) for r in group]
    (ROOT/filename).write_text(json.dumps(rows,indent=2)+"\n")

def evaluate(job):
    from robot_grasp.mug.mug_policy import rank
    seed,scale = job
    env,obs = sample(seed,scale)
    with np.load(ROOT/"policy.npz") as w:
        if seed in w["seeds"]:
            raise ValueError("holdout leaked into training")
        picks = {part:rank(obs,w,part) for part in (None,"rim","handle","bridge","body")}
    cache = {}
    rows = []
    for part,i in picks.items():
        for guard in (True,False):
            if (i,guard) not in cache:
                cache[i,guard] = execute(env,seed,obs,i,guard)
            policy = (part or "auto")+("" if guard else "_old")
            rows.append(dict(policy=policy,**cache[i,guard]))
    print(seed,[r["policy"] for r in rows if r["confirmed"]],flush=True)
    return rows



def ablation(job):
    from robot_grasp.mug.mug_policy import rank, ACTIONS
    seed,scale = job
    env,obs = sample(seed,scale)
    rows = []
    with np.load(ROOT/"policy.npz") as w:
        score = w["mean"] @ [1.,-.45,-.12]
        for part in ("body","rim","bridge"):
            i = rank(obs,w,part)
            fixed = max((j for j,a in enumerate(ACTIONS) if a[0]==part),key=lambda j:score[j])
            rows.append(dict(policy=part+"_static",**execute(env,seed,obs,i,use_boost=False)))
            rows.append(dict(policy=part+"_fixed",**execute(env,seed,obs,fixed)))
    return rows


if __name__=="__main__":
    batch(legacy,TEST,"legacy.json")
    batch(baseline,TEST,"baselines.json")
    batch(evaluate,TEST,"results.json")
    batch(ablation,TEST,"ablation.json")
