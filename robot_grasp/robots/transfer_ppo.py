"""Paired single-decision PPO benchmark on deterministic MuJoCo trajectories."""
from robot_grasp.paths import PROJECT
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from robot_grasp.robots.robot_bench import ARMS, ITEMS, Trial

OUT = PROJECT/"experiments"/"transfer"
GRIPS = (.31,.37,.435,.50)
TRAIN = range(4200000,4200008)
TEST = range(4300000,4300012)
MODES = ("rule","shared","independent","transfer")


def simulate(job):
    robot,item,training = job
    env = Trial(robot,item)
    rows = []
    models = None if training else load_models()
    for seed in TRAIN if training else TEST:
        env.reset(seed,True)
        decisions = {} if training else {k:choose(env,k,models) for k in MODES}
        for i in range(len(GRIPS)) if training else sorted(set(decisions.values())):
            env.reset(seed,True)
            list(env.run(GRIPS[i]))
            rows.append(dict(env.score,action=i,modes=[k for k,v in decisions.items() if i==v]))
    print(robot,item,len(rows),sum(r["success"] for r in rows),flush=True)
    return rows


def collect(training,workers):
    jobs = [(r,i,training) for i in ITEMS for r in ARMS]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for group in pool.map(simulate,jobs) for r in group]
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/("train.json" if training else "test.json")).write_text(json.dumps(rows,indent=1)+"\n")
    return rows


def features(robot,item,xy,yaw):
    """Only calibrated morphology, category and the estimated pose are visible."""
    arm = ARMS[robot]
    shape = np.array([len(arm.home)-6, (arm.tcp-.1)*35,
                      len(arm.transmission)-1.5, arm.riser*5])
    category = np.eye(len(ITEMS))[ITEMS.index(item)]
    pose = np.r_[(np.asarray(xy)-[.39,-.12])/.025,yaw/35]
    return np.r_[1.,category,shape,pose*.25,np.outer(category,shape).ravel()]


def training_arrays(rows,robots):
    table = {}
    for r in rows:
        if r["robot"] not in robots:
            continue
        key = (r["robot"],r["item"],r["seed"])
        if r["seed"] not in TRAIN or (key,r["action"]) in table:
            raise ValueError("Invalid training split or duplicate action")
        table[key,r["action"]] = r
    x,rewards = [],[]
    for robot in robots:
        for item in ITEMS:
            for seed in TRAIN:
                outcomes = [table[(robot,item,seed),i] for i in range(len(GRIPS))]
                r = outcomes[0]
                dx,dy,da = r["pose_error_m_deg"]
                x.append(features(robot,item,np.add(r["start"],[dx,dy]),r["yaw"]+da))
                rewards.append([2.*o["success"] - (o["reason"]=="damage")
                                - .25*o["collision"] - .15*min(o["peak_N"],1.)
                                - .1*min(o["error_mm"]/35,1.) for o in outcomes])
    return np.array(x),np.array(rewards)


def probabilities(logits):
    p = np.exp(logits-logits.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)


def fit(x,rewards,seed=2020,updates=100):
    """One-step clipped PPO. Sample one action per context from the current actor."""
    rng = np.random.default_rng(seed)
    actor = np.zeros((x.shape[1],len(GRIPS)))
    critic = np.zeros(x.shape[1])
    ids = np.arange(len(x))
    for _ in range(updates):
        old = probabilities(x@actor)
        a = (rng.random((len(x),1))>old.cumsum(axis=1)[:,:-1]).sum(axis=1)
        target = rewards[ids,a]
        adv = target-x@critic
        adv = (adv-adv.mean())/(adv.std()+1e-8)
        for _ in range(5):
            p = probabilities(x@actor)
            ratio = p[ids,a]/old[ids,a]
            active = np.where(adv>=0,ratio<1.2,ratio>.8)
            delta = (np.eye(len(GRIPS))[a]-p)*(active*adv*ratio)[:,None]
            actor += .22*x.T@delta/len(x)
            critic += .08*x.T@(target-x@critic)/len(x)
    return actor


def splits():
    yield "shared",tuple(ARMS)
    for name in ARMS:
        yield "independent_"+name,(name,)
        yield "transfer_"+name,tuple(k for k in ARMS if k!=name)


def train():
    rows = json.loads((OUT/"train.json").read_text())
    models = {name:fit(*training_arrays(rows,robots)) for name,robots in splits()}
    np.savez_compressed(OUT/"actors.npz",**models)


def load_models():
    with np.load(OUT/"actors.npz",allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def choose(env,mode,models):
    if mode=="rule":
        return GRIPS.index(.435)
    obs = env.observe()
    x = features(env.robot,env.item,obs["pick_xy_m"],obs["yaw_deg"])
    key = mode if mode=="shared" else mode+"_"+env.robot
    return int(np.argmax(x@models[key]))


def report(rows):
    lines = ["| 机械臂 | 策略 | 成功 | 损伤 | 碰撞 | 平均峰值力 N | 成功时平均落点误差 mm |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for robot in (*ARMS,None):
        for mode in MODES:
            group = [r for r in rows if mode in r["modes"] and (not robot or r["robot"]==robot)]
            good = [r for r in group if r["success"]]
            damage = sum(r["reason"]=="damage" for r in group)
            collisions = sum(r["collision"] for r in group)
            load = np.mean([r["peak_N"] for r in group])
            error = f'{np.mean([r["error_mm"] for r in good]):.2f}' if good else "—"
            label = ARMS[robot].label if robot else "合计"
            lines.append(f"| {label} | {mode} | {len(good)}/{len(group)} | {damage} | {collisions} | {load:.3f} | {error} |")
    (OUT/"scores.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["collect","train","test","all"],default="all",nargs="?")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    if args.phase in ("all","collect"):
        collect(True,args.workers)
    if args.phase in ("all","train"):
        train()
    if args.phase in ("all","test"):
        report(collect(False,args.workers))
