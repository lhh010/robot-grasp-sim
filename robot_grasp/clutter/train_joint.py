"""Masked discrete PPO with Monte Carlo returns and a tabular state baseline."""
from robot_grasp.paths import DATA_DIR
import json
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robot_grasp.clutter.clutter import layout, Detection
from robot_grasp.clutter.joint_policy import FEATURES, MODEL, actions, probabilities
from robot_grasp.clutter.push_grasp import moved


@lru_cache(maxsize=12000)
def cached(state, history):
    poses = [Detection(*p) for p in state]
    previous = [dict(target=t,reason=r) for t,r in history]
    return actions(poses,{},previous)


@lru_cache(maxsize=256)
def initial(seed):
    return tuple(tuple(p.record().values()) for p in layout(np.random.default_rng(seed)).values())


def proxy(seed, w, rng):
    # Approximate planar sliding and stochastic failure. No geometric policy labels.
    state,history = initial(seed),()
    steps, count = [],0
    while state:
        opts,x = cached(state,history)
        if not opts:
            break
        p = probabilities(x,w)
        i = int(rng.choice(len(opts),p=p))
        a = opts[i]
        j = a["index"]
        obj = Detection(*state[j])
        if "mm" in a:
            ok = rng.random() < .72-.18*a["axis"]
            history += ((obj.shape,"pushed" if ok else "force"),)
            reward = -.10-.002*a["mm"] if ok else -.28
            if ok:
                delta = np.array(a["direction"])*(a["mm"]-rng.choice([0,5]))*.001
                after = moved(obj,delta)
                state = state[:j]+(tuple(after.record().values()),)+state[j+1:]
        else:
            ok = rng.random() < .92-.10*(a["clearance_mm"]<8)-.08*(a["offset"]!=0)
            reward = 1. if ok else -.45
            count += int(ok)
            state = state[:j]+state[j+1:]
        steps.append((x,i,p[i],reward))
    return steps,count


def update(batch, w, values, lr):
    samples = []
    for steps,count in batch:
        ret = .5*(count==3)
        for x,i,old,r in reversed(steps):
            ret = r+.96*ret
            key = (int(np.sum(x[:,0]==0)),bool(x[:,0].any()))
            samples.append((x,i,old,ret,key))
    if not samples:
        return
    adv = np.array([ret-values.get(key,0.) for _,_,_,ret,key in samples])
    for key in {s[-1] for s in samples}:
        target = np.mean([s[3] for s in samples if s[-1]==key])
        values[key] = .5*values.get(key,target)+.5*target
    adv = (adv-adv.mean())/(adv.std()+1e-8)
    for _ in range(6):
        grad = np.zeros_like(w)
        for (x,i,old,_,_),v in zip(samples,adv):
            p = probabilities(x,w)
            ratio = p[i]/old
            if (v>0 and ratio>1.2) or (v<0 and ratio<.8):
                continue
            grad += v*ratio*(x[i]-p@x)
        w += lr*grad/len(samples)


def physical(job):
    import mujoco as mj
    from robot_grasp.clutter.clutter import HEIGHT, WIDTH
    from robot_grasp.clutter.clutter_env import Table
    seed,w = job
    env = Table()
    env.setup(seed,"joint")
    env.joint_weights = w
    env.joint_rng = np.random.default_rng(seed)
    with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
        list(env.run_table(renderer))
    steps = []
    for decision,s in zip(env.decisions,env.log,strict=True):
        reward = {"pass":1.,"pushed":0.,"damage":-.6,"contact":-.8}.get(s["reason"],-.22)
        steps.append((*decision,reward-.012*s["duration"]))
    return steps,env.score["count"]


def blocked(w,log):
    # Separate curriculum and value baseline for layouts with a blocked pair.
    seeds = [83000,83011,83014,83016,83017,83022,83023,83024,83028,83030,83036,83037]
    values = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i in range(0,len(seeds),4):
            batch = list(pool.map(physical,[(s,w) for s in seeds[i:i+4]]))
            update(batch,w,values,.35)
            row = dict(stage="blocked",episodes=len(batch),steps=sum(len(s) for s,_ in batch),
                       pushes=sum(int(x[j,0]) for steps,_ in batch for x,j,_,_ in steps),
                       settled=sum(c for _,c in batch),weights=w.round(6).tolist())
            log.append(row)
            print(row,flush=True)
    np.savez(MODEL,features=FEATURES,weights=w)
    (DATA_DIR / "joint_training.json").write_text(json.dumps(dict(features=FEATURES,history=log),
                                                  indent=2)+"\n",encoding="utf-8")


def main():
    rng = np.random.default_rng(712)
    w = np.zeros(len(FEATURES))
    values,log = {},[]
    def train(batch,stage,lr):
        update(batch,w,values,lr)
        row = dict(stage=stage,episodes=len(batch),steps=sum(len(s) for s,_ in batch),
                   settled=sum(c for _,c in batch),weights=w.round(6).tolist())
        log.append(row)
        print(len(log),stage,row["steps"],row["settled"],w[:5].round(2),flush=True)
    for _ in range(32):
        train([proxy(int(seed),w,rng) for seed in rng.integers(81000,81160,48)],"proxy",1.1)
    with ProcessPoolExecutor(max_workers=2) as pool:
        for start in range(82000,82012,4):
            train(list(pool.map(physical,[(s,w) for s in range(start,start+4)])),"mujoco",.18)
    blocked(w,log)


if __name__=="__main__":
    main()
