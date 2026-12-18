"""Sequential exploration decisions using RGB-D and first-touch feedback."""
from robot_grasp.paths import WEIGHTS_DIR
from functools import lru_cache
import numpy as np

from robot_grasp.exploration.active_touch import explore
from robot_grasp.core.lab import TARGET
from robot_grasp.exploration.touch_policy import infer, readings

MODEL = WEIGHTS_DIR / "exploration.npz"
PLANS = ((),(.24,),(.32,),(.24,.32),(.32,.24))


def context(p,choice,prior):
    return np.array([1.,p.shape=="cube",p.shape=="bar",abs(p.yaw)/35,
                     min(choice["clearance_mm"]/40,1),abs(choice["offset"])/.011,
                     prior["damage"]*3,prior["success"]])


def feedback(x,t):
    return np.r_[x,readings(t)]


@lru_cache(maxsize=1)
def policy():
    with np.load(MODEL,allow_pickle=False) as f:
        return dict(f)


def probe(env,close,lift,scan,p,choice):
    x = context(p,choice,scan["forecast"])
    log = scan["exploration"] = dict(context=x.tolist(),cycles=[],seconds=0.)
    if env.schedule is None:
        model = policy()
        scores = x@model["first"]
        log["scores"] = scores.tolist()
        plan = PLANS[int(scores.argmax())]
    else:
        plan = env.schedule
    log["targets"] = list(plan)
    if not plan:
        return None
    for cycle in range(2):
        if cycle>=len(plan):
            break
        pressure = plan[cycle]
        reason = yield from explore(env,close,lift,scan,pressure,cycle>0)
        t = scan["touch"]
        t["pressure"] = pressure
        log["cycles"].append(t)
        log["seconds"] += t["seconds"]
        if reason:
            return reason
        est = infer(t,p.shape,scan["forecast"]["damage"])
        t["estimate"] = est
        if cycle==0 and env.schedule is None:
            i = int(pressure==.32)
            gain = float(feedback(x,t)@model["again"][:,i])
            log["repeat_gain"] = gain
            if gain>0:
                plan = PLANS[3+i]
                log["targets"] = list(plan)
    # Respect the more conservative force limit when both readings are available.
    best = min((v["estimate"] for v in log["cycles"]),key=lambda a:a["cap"])
    scan["before_close"] = best
    env.touch_cap = best["cap"]
    env.target = min(TARGET,env.touch_cap)
