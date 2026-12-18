"""Generate disjoint exploration episodes for material and action-risk learning."""
from robot_grasp.paths import DATA_DIR
import json
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import HEIGHT, WIDTH, SHAPES
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.clutter.joint_policy import load
from robot_grasp.exploration.risk_policy import OFFSETS

DATA = DATA_DIR / "risk_samples.json"


def collect(seed):
    env = Table()
    env.setup(seed,"joint")
    env.joint_rng = np.random.default_rng(seed)
    env.joint_weights = load()*(.55 if seed%2 else 1.)
    env.force_offset = OFFSETS[seed%3]
    samples = []
    with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
        list(env.run_table(renderer))
    for scan,step in zip(env.scans,env.log):
        samples.append(dict(seed=seed,objects=scan["objects"],action=step,
                            label=env.materials[SHAPES.index(step["target"])]))
    return samples


if __name__=="__main__":
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for samples in pool.map(collect,range(84000,84036)):
            rows.extend(samples)
            print(len(rows),[r["action"]["reason"] for r in samples],flush=True)
            DATA.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
