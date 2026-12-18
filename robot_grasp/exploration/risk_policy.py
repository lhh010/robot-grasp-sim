"""Material posterior from a test lift, and risk-aware residual policy."""
from robot_grasp.paths import WEIGHTS_DIR
from functools import lru_cache

import numpy as np

from robot_grasp.clutter.joint_policy import actions, load as prior, probabilities

MODEL = WEIGHTS_DIR / "risk_ppo.npz"
OFFSETS = (-.055,0.,.025)
MID = np.array([.078,1.31,325.])
SPAN = np.array([.040,.19,145.])


@lru_cache(maxsize=1)
def load():
    with np.load(MODEL,allow_pickle=False) as z:
        return dict(z)


def probe_features(probe):
    slip,mm,left,right = probe
    return np.clip([np.log1p(max(slip,0)*10)-1,(mm-3.5)/2,
                    (left+right-1.06)*10,abs(left-right)*10,
                    ((left+right)*1000/max(mm,.1)-325)/145],-2,2)


def network(weights,key,x):
    w,b,u,c = (weights[key+str(i)] for i in range(4))
    return np.tanh(x@w+b)@u+c


def material(weights,probe):
    return np.clip(network(weights,"m",np.asarray(probe_features(probe))),-1,1)


def features(p,a,offset,mat):
    push = "mm" in a
    return [push,p.shape=="cube",p.shape=="round",abs(p.yaw)/45,
            abs(a.get("offset",0))/.011,a.get("mm",0)/100,a.get("axis",0),
            offset/.055,mat is not None,*(np.zeros(3) if mat is None else mat)]


def predict(weights,x):
    out = network(weights,"r",np.asarray(x,float))
    y = out[:,:3]
    p = np.exp(y-y.max(axis=1,keepdims=True))
    p /= p.sum(axis=1,keepdims=True)
    return np.column_stack((p[:,:2],np.clip(12+8*out[:,3],1,30)))


def terms(pred):
    # Monotone residual features: raising damage or cost cannot increase a logit.
    return pred*np.array([1.,-1.,-.05])


def describe(row):
    return dict(zip(("success","damage","seconds"),map(float,row)))


def select(poses,attempts,previous,scan):
    opts,x = actions(poses,attempts,previous)
    if not opts:
        return None,None
    w = load()
    estimates = predict(w,[features(poses[a["index"]],a,0.,None) for a in opts])
    logits = x@prior()+terms(estimates)@w["actor"]
    p = probabilities(logits[:,None],np.ones(1))
    i = int(p.argmax())
    scan["forecast"] = describe(estimates[i])
    return opts[i],(x,i,float(p[i]))


def refine(p,a,probe,scan):
    w = load()
    mat = material(w,probe)
    preds = predict(w,[features(p,a,d,mat) for d in OFFSETS])
    logits = terms(preds)@w["actor"]-np.abs(OFFSETS)*w["change"]
    i = int(logits.argmax())
    scan["after_probe"] = dict(material=(MID+mat*SPAN).tolist(),
                              alternatives=[describe(y) for y in preds],index=i,
                              offset=OFFSETS[i],**describe(preds[i]))
    return OFFSETS[i]
