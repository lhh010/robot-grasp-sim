from robot_grasp.mug.mug_direction import Directional, trial, MUG
import numpy as np
import mujoco as mj
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from robot_grasp.household.household_learning import observe,reset_scene
from robot_grasp.vision.vision_env import capture
from robot_grasp.vision.rgbd import HEIGHT,WIDTH

def estimate(depth):
    xy,z,_,_ = observe(depth)
    height = np.percentile(z,95)
    top = xy[z>height*.93]
    center = (top.max(axis=0)+top.min(axis=0))/2
    far = xy[np.linalg.norm(xy-center,axis=1)>height*.57]
    if len(far)<3:
        raise ValueError("missing mug handle in depth")
    u = far.mean(axis=0)-center
    return center,np.degrees(np.arctan2(u[1],u[0])),float(height/.04065)


# Part, radial offset mm, TCP above rim mm, yaw offset, pitch, aperture control, N.
ACTIONS = [
    ("rim",0,6,0,0,160,.52),
    ("rim",0,7,0,0,160,.55),
    ("rim",0,6,0,8,160,.53),
    ("rim",0,7,0,-8,160,.53),
    ("rim",0,5,0,0,160,.49),
    ("handle",34,-20,0,0,48,.56),
    ("handle",35,-17,0,15,48,.56),
    ("bridge",9,-15,75,0,204,.47),
    ("bridge",9,-15,-75,0,204,.47),
    ("bridge",9,-15,85,0,204,.47),
    ("bridge",9,-15,-85,0,204,.47),
    ("bridge",9,-17,80,8,204,.49),
    ("bridge",9,-17,-80,-8,204,.49),
    ("body",0,-17,0,0,160,.5),
    ("body",0,-17,0,10,160,.52),
]
ACTIONS.extend(("rim",0,5,a,0,160,.47) for a in (35,-35,48,-48,60,-60,25,-25))
ROOT = Path("experiments/directional")


def matched(part,lift):
    if part == "bridge":
        return sum(n for key,n in lift.items() if key.split("/").count("handle")==1)>=3
    return lift.get(f"{part}/{part}",0)>=3


def sample(seed,scale):
    env = Directional(scale)
    reset_scene(env,MUG,seed,scale)
    with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
        center,yaw,size = estimate(capture(renderer,env,seed)[1])
    return env,(center,float(yaw),size)


def execute(env,seed,obs,i,guard=True,use_boost=True):
    part = ACTIONS[i][0]
    row = trial(env,seed,obs,ACTIONS[i],guard,use_boost)
    hit = matched(part,row["lift"])
    return dict(seed=seed,scale=env.scale,obs=[*obs[0].tolist(),*obs[1:]],action=i,
                part=part,guard=guard,confirmed=hit and row["success"],**row)


def collect(k):
    seed = 880000+k
    env,obs = sample(seed,(.91,.98,1.04,1.1)[k%4])
    rows = [execute(env,seed,obs,i) for i in range(len(ACTIONS))]
    print(seed,[r["action"] for r in rows if r["confirmed"]],flush=True)
    return rows


def train_data():
    ROOT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as pool, (ROOT/"train.jsonl").open("w") as f:
        for rows in pool.map(collect,range(20)):
            for row in rows:
                print(json.dumps(row),file=f)
            f.flush()


def kernel(x,anchors):
    # Local similarity in camera position, handle direction and apparent size.
    d = (np.atleast_2d(x)[:,None,:]-anchors)/[.05,.04,25,.09]
    return np.exp(-.5*np.sum(d*d,axis=-1))


def fit(rows):
    grid = {(r["seed"],r["action"]):r for r in rows}
    seeds = sorted(set(r["seed"] for r in rows))
    if len(grid)!=len(rows) or len(rows)!=len(seeds)*len(ACTIONS):
        raise ValueError("expected one trial per scene and action")
    anchors = np.array([grid[s,0]["obs"] for s in seeds])
    labels = np.empty((len(seeds),len(ACTIONS),3))
    for k,s in enumerate(seeds):
        for i,a in enumerate(ACTIONS):
            r = grid[s,i]
            if not np.allclose(r["obs"],anchors[k]) or r["part"]!=a[0]:
                raise ValueError("inconsistent input or action")
            labels[k,i] = r["confirmed"],r["damage"],r["reason"]=="slip"
    mean = labels.mean(axis=0)
    residual = (labels-mean).reshape(len(seeds),-1)
    coef = np.linalg.solve(kernel(anchors,anchors)+2*np.eye(len(seeds)),residual)
    return dict(anchors=anchors,mean=mean,coef=coef,seeds=seeds,actions=json.dumps(ACTIONS))


def train():
    rows = [json.loads(line) for line in (ROOT/"train.jsonl").read_text().splitlines()]
    w = fit(rows)
    np.savez_compressed(ROOT/"policy.npz",**w)


def rank(obs,w,part=None):
    if str(w["actions"])!=json.dumps(ACTIONS):
        raise ValueError("action catalogue mismatch")
    xy,yaw,size = obs
    raw = kernel(np.r_[xy,yaw,size],w["anchors"])@w["coef"]
    pred = np.clip(w["mean"]+raw.reshape(-1,3),0,1)
    scores = pred @ [1.,-.45,-.12]
    ids = [i for i,a in enumerate(ACTIONS) if part is None or part==a[0]]
    if not ids:
        raise ValueError("unsupported part")
    return max(ids,key=lambda i:scores[i])


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect",action="store_true")
    if parser.parse_args().collect:
        train_data()
    train()
