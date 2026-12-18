"""Separate open-set check using native workcell shapes excluded from fitting."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter_env import Table
from robot_grasp.household.household_learning import observe, predict_depth, proposals, reset_scene, run, select_pose
from robot_grasp.vision.rgbd import HEIGHT, WIDTH, NoDetection
from robot_grasp.vision.vision_env import capture


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--per-class",type=int,default=8)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--grasp",action="store_true",help="also do paired unlabeled physical grasp trials")
    a=p.parse_args()
    if a.per_class<1:
        p.error("--per-class must be positive")
    with np.load(a.model,allow_pickle=False) as f:
        w=dict(f)
    env=Table()
    rows=[]
    with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
        for i,shape in enumerate(env.items):
            for k in range(a.per_class):
                seed=470000+10000*i+k
                reset_scene(env,i,seed,1.)
                _,depth=capture(renderer,env,seed)
                try:
                    prediction=predict_depth(depth,w)
                except NoDetection:
                    prediction={"category":"not_detected"}
                row=dict(shape=shape,seed=seed,**prediction)
                if a.grasp:
                    opts=proposals(observe(depth)) if prediction["category"]!="not_detected" else []
                    for policy,learned in (("learned",True),("geometry",False)):
                        if not opts:
                            row[policy]=dict(success=False,damage=False,reason="not_detected")
                            continue
                        pose=opts[select_pose(opts,w,learned)][0]
                        row[policy]=run(env,i,seed,1.,pose,prediction["category"],"adaptive")
                rows.append(row)
                if a.grasp:
                    print(shape,seed,row["category"],row["learned"]["reason"],row["geometry"]["reason"],flush=True)
    summary=dict(n=len(rows),rejected=sum(r["category"]=="unknown" for r in rows),
                 not_detected=sum(r["category"]=="not_detected" for r in rows))
    if a.grasp:
        for policy in ("learned","geometry"):
            summary[policy+"_success"]=sum(r[policy]["success"] for r in rows)
            summary[policy+"_damage"]=sum(r[policy]["damage"] for r in rows)
    a.out.write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+"\n",encoding="utf-8")
    print(summary)


if __name__=="__main__":
    main()
