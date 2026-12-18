"""Collect pre-grasp traces with frozen v0.11 decisions on separate tables."""
from robot_grasp.paths import DATA_DIR
import json
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj

from robot_grasp.clutter.clutter import HEIGHT, WIDTH
from robot_grasp.clutter.clutter_env import Table

DATA = DATA_DIR / "active_samples.json"
SEEDS = range(85000,85036)


def collect(seed):
    env = Table()
    env.setup(seed,"risk")
    env.collect_touch = True
    with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
        list(env.run_table(renderer))
    rows = []
    for scan,step in zip(env.scans,env.log):
        if "touch" in scan:
            rows.append(dict(seed=seed,touch=scan["touch"],shape=step["target"],
                             prior=scan["forecast"],material=step["material"],
                             reason=step["reason"],peak=step["peak_N"]))
    return rows


if __name__=="__main__":
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for seed,samples in zip(SEEDS,pool.map(collect,SEEDS)):
            rows.extend(samples)
            print(seed,[(r["reason"],round(r["touch"]["peak"],3)) for r in samples],flush=True)
            DATA.write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
