"""Replay the old fixture geometry and instrument v0.15 holdout contacts."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import HEIGHT, WIDTH
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.household.household import detect
from robot_grasp.household.household_learning import (CLASSES, START, classify, frames, observe,
                                proposals, reset_scene, run, select_pose)
from robot_grasp.household.mug_grasp_samples import LoggedMug, MUG, PARTS
from robot_grasp.vision.vision_env import capture


def legacy(cls):
    rows = []
    tables = {}
    for j,name,variant,i,scale,seed in frames("test",10):
        if j != cls:
            continue
        if scale not in tables:
            tables[scale] = Table(variant,household_scale=scale)
        env = tables[scale]
        reset_scene(env,i,seed,scale)
        with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
            _,depth = capture(renderer,env,seed)
        # Same depth percentiles, fixture category, fixed wrist and fixed height.
        # Replace the three known lanes by one window covering the randomized item.
        det = detect(depth,[name],lanes=[START[0]],half_width=.102)
        if not det:
            raise RuntimeError(f"Missing fixture target {seed}")
        pose = [det[0].x,det[0].y,0.,.024,0.]
        rows.append(dict(seed=seed,name=name,scale=scale,pose=pose,
                         **run(env,i,seed,scale,pose,name,"plan")))
        print(seed,name,rows[-1]["reason"],flush=True)
    return rows


def mug(job):
    k,model = job
    seed,scale = 970000+k,(.95,1.08)[k%2]
    with np.load(model,allow_pickle=False) as f:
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
        for mode in ("risk","adaptive"):
            env.prepare_log()
            outcome = run(env,MUG,seed,scale,pose,name,mode)
            parts = [p for p in PARTS if env.lift_pairs[f"{p}/{p}"]>=3]
            rows.append(dict(seed=seed,scale=scale,mode=mode,category=name,
                             policy="learned" if learned else "geometry",pose=pose.tolist(),
                             lift_pairs=dict(env.lift_pairs),
                             confirmed=parts if outcome["success"] else [],**outcome))
    print(seed,[r["reason"] for r in rows],flush=True)
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("legacy","mug"))
    parser.add_argument("--root",type=Path,default=Path("experiments"))
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    if args.task=="legacy":
        fn,jobs,out = legacy,range(4),args.root/"household"/"legacy.json"
    else:
        model = args.root/"household"/"household_model.npz"
        fn,jobs,out = mug,[(i,model) for i in range(8)],args.root/"mug"/"paired.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for group in pool.map(fn,jobs) for r in group]
    out.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
