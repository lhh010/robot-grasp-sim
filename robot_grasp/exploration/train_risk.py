"""Fit two small sensor models, then a clipped residual actor on their predictions."""
from robot_grasp.paths import DATA_DIR
import json

import numpy as np

from robot_grasp.clutter.clutter import Detection
from robot_grasp.exploration.collect_risk import DATA
from robot_grasp.clutter.joint_policy import actions, load as prior
from robot_grasp.exploration.risk_policy import (MID, SPAN, MODEL, OFFSETS, features, probe_features,
                         material, predict, terms)


def fit(weights,key,x,y,rng,epochs):
    x,y = np.asarray(x,float),np.asarray(y,float)
    params = [rng.normal(0,.25,(x.shape[1],10)),np.zeros(10),
              rng.normal(0,.1,(10,y.shape[1])),np.zeros(y.shape[1])]
    m,v = [[np.zeros_like(a) for a in params] for _ in range(2)]
    for t in range(1,epochs+1):
        w,b,u,c = params
        h = np.tanh(x@w+b)
        z = h@u+c
        if key=="r":
            # Softmax cross entropy for success / damage / other, MSE for cost.
            raw = z[:,:3]
            q = np.exp(raw-raw.max(axis=1,keepdims=True))
            z[:,:3] = q/q.sum(axis=1,keepdims=True)
        dz = (z-y)/len(x)
        dh = (dz@u.T)*(1-h*h)
        for i,g in enumerate((x.T@dh,dh.sum(0),h.T@dz,dz.sum(0))):
            if i in (0,2):
                g += .008*params[i]
            m[i] = .9*m[i]+.1*g
            v[i] = .999*v[i]+.001*g*g
            params[i] -= .016*m[i]/(1-.9**t)/(np.sqrt(v[i]/(1-.999**t))+1e-8)
    weights.update({key+str(i):a for i,a in enumerate(params)})


def train_actor(contexts):
    # Model-based one-step PPO. Integrate over all categorical actions exactly.
    # The joint PPO remains the long-horizon prior. Only risk residuals are fitted.
    # Preserve the explicit time price even if short failures make its
    # unconstrained gradient point down. PPO can raise any of the three prices.
    prices = np.array([1.,1.6,.3])
    theta = prices.copy()
    trace = []
    for epoch in range(24):
        batch = []
        for prior_logits,x in contexts:
            logits = prior_logits+x@theta
            old = np.exp(logits-logits.max())
            old /= old.sum()
            reward = x@prices
            batch.append((prior_logits,x,old,reward-old@reward,old@reward))
        trace.append(float(np.mean([s[-1] for s in batch])))
        for _ in range(4):
            grad = np.zeros_like(theta)
            for base,x,old,adv,_ in batch:
                z = base+x@theta
                p = np.exp(z-z.max())
                p /= p.sum()
                ratio = p/old
                keep = ~(((adv>0)&(ratio>1.2))|((adv<0)&(ratio<.8)))
                grad += (p*adv*keep)@(x-p@x)
            theta = np.clip(theta+1.5*grad/len(batch),prices,4)
    return theta,trace


def train(rows):
    rng = np.random.default_rng(111)
    weights = {}
    samples = [r for r in rows if r["action"].get("probe")]
    fit(weights,"m",[probe_features(r["action"]["probe"]) for r in samples],
        [(np.array(r["label"])-MID)/SPAN for r in samples],rng,150)
    x,y = [],[]
    contexts = []
    for row in rows:
        s = row["action"]
        p = Detection(**row["objects"][s["choice"]["index"]])
        label = {"pass":0,"pushed":0,"damage":1}.get(s["reason"],2)
        for reading in ([None,s["probe"]] if s.get("probe") else [None]):
            mat = None if reading is None else material(weights,reading)
            x.append(features(p,s["choice"],s.get("force_offset",0.),mat))
            y.append([*np.eye(3)[label],(s["duration"]-12)/8])
    fit(weights,"r",x,y,rng,85)
    weights["change"] = np.array(2.)
    for row in rows:
        poses = [Detection(**p) for p in row["objects"]]
        s = row["action"]
        opts,base = actions(poses,{},[])
        if len(opts)>1:
            est = predict(weights,[features(poses[a["index"]],a,0.,None) for a in opts])
            contexts.append((base@prior(),terms(est)))
        if s.get("probe"):
            p = poses[s["choice"]["index"]]
            mat = material(weights,s["probe"])
            est = predict(weights,[features(p,s["choice"],d,mat) for d in OFFSETS])
            contexts.append((-np.abs(OFFSETS)*weights["change"],terms(est)))
    weights["actor"],curve = train_actor(contexts)
    return weights,dict(samples=len(rows),probes=len(samples),contexts=len(contexts),
                        coefficients=weights["actor"].tolist(),predicted_reward=curve)


if __name__=="__main__":
    rows = json.loads(DATA.read_text(encoding="utf-8"))
    if {r["seed"] for r in rows}!=set(range(84000,84036)):
        raise ValueError("Run python -m robot_grasp.exploration.collect_risk to completion first")
    weights,summary = train(rows)
    np.savez(MODEL,**weights)
    (DATA_DIR / "risk_training.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(summary)
