"""Physical rollouts for contextual PPO. Only camera features go to the actor."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from robot_grasp.mug.mug_policy import sample
from robot_grasp.mug.mug_thread import Threading, POSES, STOCK, attempt

ROOT = Path("experiments/threading")
TRAIN = [(1980000+i,(.91,.98,1.04,1.1)[i%4]) for i in range(20)]


def collect(job):
    seed,scale = job
    _,obs = sample(seed,scale)
    rows = []
    for tool in (True,False):
        env = Threading(scale,tool)
        for i in (range(len(POSES)) if tool else STOCK):
            result = attempt(env,seed,obs,POSES[i])
            rows.append(dict(seed=seed,scale=scale,obs=[*obs[0].tolist(),float(obs[1]),obs[2]],
                             tool=tool,action=i,**result))
        print(seed,tool,[(r["action"],r["reason"],r["loaded"]) for r in rows if r["tool"]==tool],flush=True)
    return rows


def batch(fn,jobs,name):
    ROOT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as pool, (ROOT/name).open("w") as f:
        for group in pool.map(fn,jobs):
            for r in group:
                print(json.dumps(r),file=f)
            f.flush()


if __name__=="__main__":
    batch(collect,TRAIN,"train.jsonl")
