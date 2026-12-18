"""One-step PPO over discrete SE(3) trajectories using a frozen rollout table."""
import json
import numpy as np
from robot_grasp.mug.mug_rollouts import ROOT, TRAIN
from robot_grasp.mug.mug_thread import POSES, STOCK

N = len(POSES)


def features(obs):
    z = (np.asarray(obs)-[.49,-.15,0,1])/[.046,.03,39,.10]
    return np.concatenate([z,z*z,np.ones_like(z[...,0:1])],axis=-1)


def reward(r):
    return (2.*r["success"] - 1.2*r["damage"] - .5*(r["reason"]=="slip")
            - .4*r["hit"] - .01*r["duration"] + .3*r["raised"]
            + .7*(r["loaded"] and r["success"]))


def probabilities(x,w,mask):
    logits = np.tanh(x@w["hidden"])@w["actor"]
    logits = np.where(mask,logits,-np.inf)
    if not np.all(mask.any(axis=-1)):
        raise ValueError("empty action mask")
    p = np.exp(logits-logits.max(axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)


def fit(rows,tool):
    ids = range(N) if tool else STOCK
    data = {(r["seed"],r["action"]):r for r in rows if r["tool"]==tool}
    mask = np.zeros((len(TRAIN),N),bool)
    pay = np.zeros_like(mask,float)
    inputs = []
    for k,(seed,scale) in enumerate(TRAIN):
        obs = data[seed,0]["obs"]
        inputs.append(obs)
        for i in ids:
            r = data[seed,i]
            if r["scale"]!=scale or r["obs"]!=obs:
                raise ValueError("unpaired scene")
            mask[k,i] = r["reason"] not in ("blocked","IK")
            pay[k,i] = reward(r)
    valid = mask.any(axis=1)
    x = features(inputs)[valid]
    pay,mask = pay[valid],mask[valid]
    rng = np.random.default_rng(1701)
    w = dict(hidden=rng.normal(0,.3,(x.shape[1],24)),actor=np.zeros((24,N)),
             critic=np.zeros(x.shape[1]))
    m,v = [{k:np.zeros_like(a) for k,a in w.items()} for _ in range(2)]
    trace = []
    for epoch in range(120):
        prob = probabilities(x,w,mask)
        trace.append(float(np.mean((prob*pay).sum(1))))
        # Draw new actions from the current policy, never regress on unchosen returns.
        b = rng.integers(len(x),size=128)
        actions = (prob[b].cumsum(1)<rng.random((len(b),1))).sum(1)
        old = prob[b,actions]
        returns = pay[b,actions]
        state = x[b]
        advantage = returns-state@w["critic"]
        advantage = (advantage-advantage.mean())/(advantage.std()+1e-6)
        onehot = np.eye(N)[actions]
        for j in range(4):
            p = probabilities(state,w,mask[b])
            ratio = p[np.arange(len(b)),actions]/old
            clipped = ((ratio>1.2)&(advantage>0)) | ((ratio<.8)&(advantage<0))
            grad = (onehot-p)*np.where(clipped,0,ratio*advantage)[:,None]
            logp = np.log(p+1e-12)
            grad -= .025*p*(logp-(p*logp).sum(1,keepdims=True))
            h = np.tanh(state@w["hidden"])
            grads = dict(actor=h.T@grad,hidden=state.T@((grad@w["actor"].T)*(1-h*h)),
                         critic=state.T@(returns-state@w["critic"]))
            t = epoch*4+j+1
            for key,g in grads.items():
                g = g/len(b)
                m[key] = .9*m[key]+.1*g
                v[key] = .999*v[key]+.001*g*g
                w[key] += .008*(m[key]/(1-.9**t))/(np.sqrt(v[key]/(1-.999**t))+1e-8)
    fixed = np.where(mask,pay,-1.).mean(0)
    w.update(trace=trace,poses=POSES,tool=tool,fixed=np.argsort(-fixed),valid=valid)
    return w


def train():
    rows = [json.loads(s) for s in (ROOT/"train.jsonl").read_text().splitlines()]
    for tool,name in [(True,"pin"),(False,"stock")]:
        w = fit(rows,tool)
        np.savez_compressed(ROOT/(name+".npz"),**w)
        print(name,sum(w["valid"]),w["trace"][0],w["trace"][-1],w["fixed"])


if __name__=="__main__":
    train()
