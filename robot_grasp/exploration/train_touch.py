"""Regularized pre-grasp risk fit, selected by grouped out-of-fold Brier loss."""
from robot_grasp.paths import DATA_DIR
import json

import numpy as np

from robot_grasp.exploration.collect_touch import DATA, SEEDS
from robot_grasp.exploration.risk_policy import MID, SPAN
from robot_grasp.exploration.touch_policy import MODEL, readings, risk_input, sigmoid
from robot_grasp.exploration.train_risk import fit


def logistic(x,y,penalty):
    w = np.zeros(x.shape[1])
    reg = np.diag([.01]+[penalty]*(len(w)-1))
    for _ in range(25):
        p = sigmoid(x@w)
        h = x.T@((p*(1-p))[:,None]*x)+reg
        delta = np.linalg.solve(h,x.T@(p-y)+reg@w)
        w -= delta
        if np.linalg.norm(delta)<1e-8:
            break
    return w


def train(rows):
    usable = [r for r in rows if r["touch"]["result"]=="ok"]
    tactile = np.array([readings(r["touch"]) for r in usable])
    prior = np.array([r["prior"]["damage"] for r in usable])
    x = np.array([risk_input(t,r["shape"],p) for t,r,p in zip(tactile,usable,prior)])
    y = np.array([r["reason"]=="damage" for r in usable],float)
    groups = np.array([r["seed"]%6 for r in usable])
    scores = {}
    for penalty in (.5,2.,8.,32.,128.):
        out = np.empty_like(y)
        for j in range(6):
            test = groups==j
            out[test] = sigmoid(x[test]@logistic(x[~test],y[~test],penalty))
        scores[penalty] = float(np.mean((out-y)**2))
    best = min(scores,key=scores.get)
    weights = dict(risk=logistic(x,y,best))
    truth = np.array([r["material"] for r in usable])
    fit(weights,"m",tactile,((truth-MID)/SPAN)[:,:2],np.random.default_rng(851),85)
    return weights,dict(samples=len(rows),complete=len(y),damage=int(y.sum()),
                        prior_brier=float(np.mean((prior-y)**2)),cv_brier=scores,penalty=best)


if __name__=="__main__":
    rows = json.loads(DATA.read_text(encoding="utf-8"))
    if {s["seed"] for s in rows}!=set(SEEDS):
        raise ValueError("Complete python -m robot_grasp.exploration.collect_touch before training")
    weights,summary = train(rows)
    np.savez(MODEL,**weights)
    (DATA_DIR / "touch_training.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(summary)
