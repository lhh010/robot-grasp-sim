"""On-policy, four-decision PPO. Each sample comes from a fresh MuJoCo trajectory."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from robot_grasp.mug.mug_flex import Flexible, PressureRelief, LEVELS, episode
from robot_grasp.mug.mug_policy import sample
from robot_grasp.mug.mug_benchmark import TEST

ROOT = Path("experiments/compliant")
TRAIN = [(2280000+i,(.91,.98,1.04,1.1)[i%4]) for i in range(48)]
CACHE = {}


def softmax(z):
    p = np.exp(z-z.max(axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)


def simulate(job):
    seed,size,agent,rng_seed,*options = job
    factory = PressureRelief if options and options[0] else Flexible
    late = isinstance(agent,str) and agent=="late"
    if (size,late,factory) not in CACHE:
        CACHE[size,late,factory] = factory(size,late)
    if seed not in CACHE:
        CACHE[seed] = sample(seed,size)[1]
    rng = np.random.default_rng(rng_seed)
    history = []

    def act(k,x):
        state = np.r_[1.,x]
        if agent is None or late:
            return 1
        prob = softmax(state@agent[k])
        a = int(prob.argmax() if rng_seed is None else rng.choice(3,p=prob))
        history.append((k,state.tolist(),a,float(prob[a])))
        return a

    r = episode(CACHE[size,late,factory],seed,CACHE[seed],act)
    return dict(**r,history=history)


def rewards(r):
    n = len(r["history"])
    v = np.zeros(n)
    v[0] += .25*r["raised"]
    if n>1:
        v[1] += .45*r["loaded"] + .35*min(r["loaded_ms"]/500,1.)
    if n>2:
        v[2] += .25*r["retracted"]
    v[-1] += (3*r["success"]+1.4*(r["success"] and r["loaded"])
              - 2*r["damage"] - 1.5*(r["reason"] in ("slip","blocked","IK","empty"))
              - .6*(r["damage"] and r["stage"] in ("place","release"))
              - .3*r["release_peak"] - .012*r["duration"])
    return v


def update(rows,w,m,v,t):
    samples = []
    for r in rows:
        value = 0.
        for item,rew in zip(reversed(r["history"]),rewards(r)[::-1]):
            value = rew+.98*value
            samples.append((*item,value))
    for phase in range(4):
        sub = [a for a in samples if a[0]==phase]
        if not sub:
            continue
        _,x,a,old,ret = map(np.asarray,zip(*sub))
        actor,critic = w["actor"][phase],w["critic"][phase]
        adv = ret-x@critic
        adv = (adv-adv.mean())/(adv.std()+1e-6)
        for j in range(4):
            p = softmax(x@actor)
            ratio = p[np.arange(len(x)),a]/old
            stop = ((ratio>1.2)&(adv>0))|((ratio<.8)&(adv<0))
            grad = (np.eye(3)[a]-p)*np.where(stop,0,ratio*adv)[:,None]
            logp = np.log(p+1e-12)
            grad -= .04*p*(logp-(p*logp).sum(1,keepdims=True))
            for key,g in (("actor",x.T@grad),("critic",x.T@(ret-x@critic))):
                g /= len(x)
                mi,vi = m[key][phase],v[key][phase]
                mi[:] = .9*mi+.1*g
                vi[:] = .999*vi+.001*g*g
                step = t*4+j+1
                w[key][phase] += .022*(mi/(1-.9**step))/(np.sqrt(vi/(1-.999**step))+1e-8)


def train(pool):
    rng = np.random.default_rng(1801)
    w = dict(actor=np.zeros((4,10,3)),critic=np.zeros((4,10)))
    m,v = [{k:np.zeros_like(a) for k,a in w.items()} for _ in range(2)]
    with (ROOT/"train.jsonl").open("w") as f:
        for t in range(12):
            if t%3==0:
                order = rng.permutation(len(TRAIN))
            ids = order[(t%3)*16:(t%3+1)*16]
            jobs = [(*TRAIN[i],w["actor"],int(rng.integers(2**32))) for i in ids]
            rows = list(pool.map(simulate,jobs))
            for r in rows:
                print(json.dumps(dict(**r,batch=t)),file=f)
            f.flush()
            update(rows,w,m,v,t)
            print(t,sum(r["success"] for r in rows),sum(r["success"] and r["loaded"] for r in rows),
                  [r["reason"] for r in rows if not r["success"]],flush=True)
    np.savez_compressed(ROOT/"ppo.npz",**w,levels=LEVELS)


def late_control(pool):
    jobs = [(*job,"late",None) for job in TEST]
    with (ROOT/"late.jsonl").open("w") as f:
        for r in pool.map(simulate,jobs):
            print(json.dumps(dict(**r,policy="late")),file=f)


def evaluate(pool):
    with np.load(ROOT/"ppo.npz") as w:
        actor = w["actor"]
    jobs = [(*job,policy,None) for job in TEST for policy in (None,actor)]
    with (ROOT/"test.jsonl").open("w") as f:
        for i,r in enumerate(pool.map(simulate,jobs)):
            print(json.dumps(dict(**r,policy=("fixed","ppo")[i%2])),file=f)


if __name__=="__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--train",action="store_true")
    p.add_argument("--late-only",action="store_true")
    args = p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        if args.train:
            train(pool)
        late_control(pool)
        if not args.late_only:
            evaluate(pool)
