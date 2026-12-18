"""Refit the class head with dimensionless shape features; keep grasp weights fixed."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter_env import Table
from robot_grasp.household.household import SETS
from robot_grasp.household.household_learning import CLASSES, classify, normalized_shape, observe, reset_scene
from robot_grasp.vision.rgbd import HEIGHT, WIDTH, NoDetection
from robot_grasp.vision.vision_env import capture


def sample(stage,n):
    choices={"calibration":(570000,(.92,1.07)),"check":(670000,(.87,1.12)),
             "open":(770000,(1.,))}
    base,scales=choices[stage]
    for i,name in enumerate(CLASSES if stage!="open" else ("cube","bar","round")):
        variant=None if stage=="open" else ("mug" if name=="mug" else "bottle")
        index=i if stage=="open" else SETS[variant].index(name)
        for scale in scales:
            env=Table(variant,household_scale=scale)
            with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
                for k in range(n):
                    seed=base+10000*i+1000*scales.index(scale)+k
                    reset_scene(env,index,seed,scale)
                    try:
                        image=observe(capture(renderer,env,seed)[1])[2]
                    except NoDetection:
                        image=None
                    yield dict(name=name,seed=seed,scale=scale,image=image)


def predict(row,w):
    if row["image"] is None:
        return "not_detected"
    label,dist=classify(row["image"],w)
    return CLASSES[label] if dist<=float(w["threshold"]) else "unknown"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    a=p.parse_args()
    with np.load(a.run/"household_model.npz",allow_pickle=False) as f:
        old=dict(f)
    data=json.loads((a.run/"fit_data.json").read_text(encoding="utf-8"))["train"]
    x=normalized_shape([r["image"] for r in data if r["image"] is not None])
    y=np.array([r["cls"] for r in data if r["image"] is not None])
    cm,cs=x.mean(0),x.std(0).clip(.005)
    z=(x-cm)/cs
    updated=dict(old,scale_invariant=True,cm=cm,cs=cs,
                 prototypes=np.array([z[y==i].mean(0) for i in range(len(CLASSES))]))
    calib=list(sample("calibration",5))
    d=[classify(r["image"],updated)[1] for r in calib if r["image"] is not None]
    updated["threshold"]=max(.18,2*float(np.quantile(d,.95)))
    np.savez(a.run/"household_model_scale_robust.npz",**updated)
    results={}
    for stage in ("check","open"):
        rows=[]
        for r in sample(stage,6):
            old_pred,new_pred=predict(r,old),predict(r,updated)
            del r["image"]
            rows.append(dict(**r,old=old_pred,new=new_pred))
        summary={mode:{"correct":sum(r[mode]==(r["name"] if stage=="check" else "unknown") for r in rows),
                       "unknown":sum(r[mode]=="unknown" for r in rows)} for mode in ("old","new")}
        results[stage]=dict(n=len(rows),summary=summary,rows=rows)
        print(stage,len(rows),summary,flush=True)
    (a.run/"calibration_check.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
