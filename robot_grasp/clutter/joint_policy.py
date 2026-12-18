"""Categorical policy over variable-sized sets of RGB-D grasp and push actions."""
from robot_grasp.paths import WEIGHTS_DIR
from functools import lru_cache

import numpy as np

from robot_grasp.clutter.clutter import candidates, center
from robot_grasp.core.grasp import START
from robot_grasp.clutter.push_grasp import push_options

MODEL = WEIGHTS_DIR / "joint_ppo.npz"
FEATURES = ("push","gain","unlock","distance","side","repeat_push","push_cube",
            "push_round","edge","clearance","frees","offset","retry","cube","round","yaw")


def actions(poses, attempts, previous):
    picks = candidates(poses,attempts)
    pushes = push_options(poses,attempts,previous,include_partial=True)
    available = len({a["index"] for a in picks})
    rows = []
    for a in picks+pushes:
        p = poses[a["index"]]
        cube, rounded = p.shape=="cube", p.shape=="round"
        if "mm" in a:
            u = np.array(a["direction"])
            end = center(p)+u*a["mm"]/1000
            row = [1,a["predicted"]-available,a["predicted"]>available,
                   a["mm"]/100,a["axis"],any(s["target"]==p.shape for s in previous),
                   cube,rounded,np.linalg.norm(end-START)*6,0,0,0,0]
        else:
            row = [0]*9+[min(a["clearance_mm"]/40,1),a["frees"],abs(a["offset"])/.011,
                         attempts.get(p.shape,0)]
        rows.append(row+[cube,rounded,abs(p.yaw)/45])
    return picks+pushes, np.asarray(rows,float).reshape(-1,len(FEATURES))


def probabilities(x, w):
    logits = x @ w
    p = np.exp(logits-logits.max())
    return p/p.sum()


@lru_cache(maxsize=1)
def load():
    with np.load(MODEL,allow_pickle=False) as z:
        if tuple(z["features"])!=FEATURES:
            raise ValueError("Incompatible joint policy")
        return z["weights"]


def select(poses, attempts, previous, weights, rng=None):
    options,x = actions(poses, attempts, previous)
    if not options:
        return None,None
    p = probabilities(x,weights)
    i = int(p.argmax() if rng is None else rng.choice(len(p),p=p))
    return options[i],(x,i,float(p[i]))
