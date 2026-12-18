"""Freeze v0.18 PPO, then test the pressure servo on paired and fresh seeds."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from robot_grasp.mug.mug_flex_ppo import ROOT, TEST, simulate

FRESH = [(2380000+i,(.95,1.08)[i%2]) for i in range(24)]


def check(pool,scenes,guards,filename):
    with np.load(ROOT/"ppo.npz") as w:
        actor = w["actor"]
    jobs = [(*job,agent,None,guard) for job in scenes for guard in guards
            for agent in (None,actor)]
    with (ROOT/filename).open("w") as f:
        for job,r in zip(jobs,pool.map(simulate,jobs)):
            name = "fixed" if job[2] is None else "ppo"
            print(json.dumps(dict(**r,policy=name+("_relief" if job[-1] else ""))),file=f,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        check(pool,TEST,[True],"relief.jsonl")
        check(pool,FRESH,[False,True],"fresh.jsonl")
