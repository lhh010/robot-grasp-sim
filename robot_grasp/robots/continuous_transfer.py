"""Train and evaluate continuous transfer in the v0.20 MuJoCo fixtures."""
from robot_grasp.paths import PROJECT
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path

import numpy as np

from robot_grasp.robots.continuous_control import ContinuousTrial, DEFAULT
from robot_grasp.robots.robot_bench import ARMS, ITEMS, Trial
from robot_grasp.robots.transfer_ppo import GRIPS, MODES, TEST, choose, load_models

ROOT = PROJECT
OUT = ROOT/"experiments"/"continuous_transfer"
SOURCE = tuple(a for a in ARMS if a != "so101")
SOURCE_SEEDS = range(4200100,4200104)
SUPPORT_SEEDS = range(4250100,4250103)
FRESH_SEEDS = range(4350100,4350112)
BUDGETS = (0,5,15)  # one scenario per category per seed; six attempts per scene
TARGET = "so101"

# Anchors retained in every support/source scene. The other actions explore
# continuous ranges instead of treating each coarse grip as a separate class.
ANCHORS = np.array([DEFAULT, [0.,0.,1/3,0.]])

def actions(arm,item,seed):
    rng = np.random.default_rng([601, list(ARMS).index(arm), ITEMS.index(item), seed])
    samples = np.stack([(rng.permutation(4)+rng.uniform(.18,.82,4))/2-1
                        for _ in range(4)], axis=1)
    return np.vstack([ANCHORS,samples])

def collect_job(job):
    arm,item,seeds = job
    env = ContinuousTrial(arm,item)
    rows = []
    for seed in seeds:
        for a in actions(arm,item,seed):
            env.reset(seed,True)
            rows.append(env.evaluate(a))
    print("collected",arm,item,len(rows),flush=True)
    return rows

def context(arm,item,xy,yaw):
    a = ARMS[arm]
    cat = np.eye(len(ITEMS))[ITEMS.index(item)]
    pose = np.clip(np.r_[(np.asarray(xy)-[.39,-.12])/.027,yaw/40],-1,1)
    # Shared calibrated coordinates; no joint vector, name one-hot, or true pose.
    morph = np.array([(len(a.home)-6)/2,(a.tcp-.1)/.03,
                      2*(len(a.transmission)-1.5),a.riser/.15])
    return cat,pose,morph

def context_row(r):
    dx,dy,da = r["pose_error_m_deg"]
    return context(r["robot"],r["item"],np.add(r["start"],[dx,dy]),r["yaw"]+da)

PAIRS = tuple(itertools.combinations(range(4),2))
def features(ctx, a, *, local=False):
    cat,pose,morph = ctx
    lst = [a,a*a*.5,np.stack([a[...,i]*a[...,j] for i,j in PAIRS],axis=-1)*.5]
    conditions = np.r_[cat*.8, pose*(.24 if local else .42)]
    if not local:
        conditions = np.r_[conditions,morph*.50]
    lst.append((a[...,None,:]*conditions[:,None]).reshape(*a.shape[:-1],-1))
    return np.concatenate(lst,axis=-1)

def reward(r):
    return (2.*r["success"] - .95*(r["reason"]=="damage") - .45*r["collision"]
            - .18*(r["reason"]=="IK") - .18*min(r["peak_N"],1.2)
            - .10*min(r["error_mm"]/35,1.))

def matrix(rows, local):
    # Center each scene on its mean exploration reward; only action-dependent
    # differences are fitted. Easier robots cannot dominate by baseline success.
    scenes = {}
    for r in rows:
        k = r["robot"],r["item"],r["seed"]
        scenes.setdefault(k,[]).append(r)
    xx,yy = [],[]
    for seq in scenes.values():
        if len(seq)!=6:
            raise ValueError("expected exactly six exploration attempts per scene")
        x = features(context_row(seq[0]),np.asarray([r["action"] for r in seq]),local=local)
        y = np.asarray([reward(r) for r in seq])
        xx.append(x-x.mean(axis=0))
        yy.append(y-y.mean())
    return np.concatenate(xx),np.concatenate(yy)

def ridge(x,y,penalty):
    return np.linalg.solve(x.T@x + penalty*np.eye(x.shape[1]), x.T@y)

def fit(source,support):
    if {r["robot"] for r in source} != set(SOURCE) or not all(r["seed"] in SOURCE_SEEDS for r in source):
        raise ValueError("source split leaked")
    if {r["robot"] for r in support} != {TARGET} or not all(r["seed"] in SUPPORT_SEEDS for r in support):
        raise ValueError("target support split leaked")
    x,y = matrix(source,False)
    w = ridge(x,y,14.)
    weights = dict(source=w)
    for n in BUDGETS[1:]:
        subset = [r for r in support if r["seed"] in list(SUPPORT_SEEDS)[:n//len(ITEMS)]]
        xs,ys = matrix(subset,False)
        xl,_ = matrix(subset,True)
        weights[f"adapt_{n}"] = ridge(xl,ys-xs@w,8.)
        if n == BUDGETS[-1]:
            weights[f"scratch_{n}"] = ridge(xl,ys,8.)
    return weights

def infer(ctx,weights,mode):
    w = weights["source"] if not mode.startswith("scratch") else None
    local = weights.get(mode)
    prior = np.array([0.,0.,-.15,-.3])
    reg = np.array([.17,.16,.15,.11])

    def score(a):
        v = -(reg*(a-prior)**2).sum(axis=-1)
        if w is not None:
            v = v+features(ctx,a)@w
        if local is not None:
            v = v+features(ctx,a,local=True)@local
        return v

    # Objective quadratic in actions; continuous projected optimization from
    # independent starts. No simulator queries at inference.
    a = np.vstack([prior,ANCHORS,np.zeros(4),np.eye(4),-np.eye(4)])
    eye = np.eye(4)*1e-4
    for _ in range(38):
        g = np.stack([(score(a+e)-score(a-e))/2e-4 for e in eye],axis=-1)
        a = np.clip(a+.35*g,-1.,1.)
    return a[int(np.argmax(score(a)))]

def evaluate_job(job):
    arm,item,seeds,split,weights = job
    env = ContinuousTrial(arm,item)
    base = Trial(arm,item) if split=="fresh" else None
    base_weights = load_models() if base else None
    rows = []
    for seed in seeds:
        env.reset(seed,True)
        obs = env.observe()
        ctx = context(arm,item,obs["pick_xy_m"],obs["yaw_deg"])
        modes = ("zero","adapt_5","adapt_15","scratch_15") if arm==TARGET else ("source_heldout",)
        chosen = {mode:infer(ctx,weights,mode) for mode in modes}
        if arm==TARGET:
            chosen["adapt_15_open_loop"] = chosen["adapt_15"]
        for mode,a in chosen.items():
            env.reset(seed,True)
            rows.append(dict(env.evaluate(a,feedback=not mode.endswith("open_loop")),mode=mode,split=split))
        if base:
            decisions = {mode:choose(env,mode,base_weights) for mode in MODES}
            for i in sorted(set(decisions.values())):
                base.reset(seed,True)
                list(base.run(GRIPS[i]))
                rows.extend(dict(base.score,mode="v020_"+m,split=split)
                            for m,b in decisions.items() if i==b)
    print("evaluated",split,arm,item,len(rows),flush=True)
    return rows

def ablate_job(job):
    item,seeds,split,weights = job
    env = ContinuousTrial(TARGET,item)
    rows = []
    for seed in seeds:
        env.reset(seed,True)
        obs = env.observe()
        a = infer(context(TARGET,item,obs["pick_xy_m"],obs["yaw_deg"]),weights,"adapt_15")
        a[3] = -1.  # disable only extra slip effort; force guard/ramp stay active
        rows.append(dict(env.evaluate(a),mode="adapt_15_no_slip",split=split))
    return rows


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    if isinstance(data,list):
        # A single complete record per line keeps changes reviewable in Git.
        payload = "[\n" + ",\n".join(" "+json.dumps(r,ensure_ascii=False,separators=(",",":"))
                                     for r in data) + "\n]\n"
    else:
        payload = json.dumps(data,ensure_ascii=False,indent=1)+"\n"
    temp.write_text(payload,encoding="utf-8")
    temp.replace(path)

def flatten(fn,jobs,workers):
    # Designed for Windows spawn as well as Linux fork.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [r for seq in pool.map(fn,jobs) for r in seq]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("collect","train","test","ablate","all"))
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--out",type=Path,default=OUT)
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    if args.step in ("collect","all"):
        jobs = [(a,i,SOURCE_SEEDS) for i in ITEMS for a in SOURCE]
        jobs += [(TARGET,i,SUPPORT_SEEDS) for i in ITEMS]
        rows = flatten(collect_job,jobs,args.workers)
        write_json(out/"source.json",[r for r in rows if r["robot"]!=TARGET])
        write_json(out/"support.json",[r for r in rows if r["robot"]==TARGET])
    if args.step in ("train","all"):
        rows = [json.loads((out/f"{f}.json").read_text(encoding="utf-8")) for f in ("source","support")]
        weights = fit(*rows)
        np.savez_compressed(out/"actors.npz",**weights)
    if args.step in ("test","all"):
        with np.load(out/"actors.npz",allow_pickle=False) as f:
            weights = dict(f)
        jobs = [(a,i,TEST,"legacy",weights) for i in ITEMS for a in ARMS]
        jobs += [(TARGET,i,FRESH_SEEDS,"fresh",weights) for i in ITEMS]
        rows = flatten(evaluate_job,jobs,args.workers)
        cached = json.loads((ROOT/"experiments"/"transfer"/"test.json").read_text(encoding="utf-8"))
        rows.extend(dict(r,mode="v020_"+m,split="legacy") for r in cached for m in r["modes"])
        keys = [(r["robot"],r["item"],r["seed"],r["mode"],r["split"]) for r in rows]
        if len(keys)!=len(set(keys)):
            raise ValueError("duplicate evaluation")
        write_json(out/"test.json",rows)
    if args.step in ("ablate","all"):
        with np.load(out/"actors.npz",allow_pickle=False) as f:
            weights = dict(f)
        jobs = [(i,list(seeds)[j:j+4],split,weights)
                for split,seeds in (("legacy",TEST),("fresh",FRESH_SEEDS))
                for i in ITEMS for j in range(0,len(seeds),4)]
        extra = flatten(ablate_job,jobs,args.workers)
        old = json.loads((out/"test.json").read_text(encoding="utf-8"))
        write_json(out/"test.json",[r for r in old if r["mode"]!="adapt_15_no_slip"]+extra)

if __name__=="__main__":
    main()
