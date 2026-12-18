"""Pre-closure damage prediction and physical parameter estimates."""
from robot_grasp.paths import WEIGHTS_DIR
from functools import lru_cache

import numpy as np

from robot_grasp.exploration.risk_policy import MID, SPAN, network

MODEL = WEIGHTS_DIR / "active_touch.npz"


def readings(trace):
    # Approximate incremental spring stiffness from measured force and displacement.
    light,press,load,release = (np.array(trace[k]) for k in ("touch","press","test_load","unload"))
    dk = (press[:2]-light[:2]).sum()*1000/max(.1,press[2]-light[2])
    static = press[:2].sum()*1000/max(.1,press[2])
    k = np.clip(.5*(dk+static),180,470)
    x = [(k-325)/145,min(press[:2])/.32,min(load[:2])/.32,
         (load[3]-.4)*5,press[3]*5,release[3]*4,
         (load[3]/max(.1,load[:2].sum())-.8)*4,
         (load[2]-press[2])*2]
    return np.clip(x,-2,2)


def risk_input(x,shape,prior):
    return np.r_[1.,x,shape=="round",shape=="bar",np.clip(prior*3,0,2)]


def sigmoid(a):
    return 1/(1+np.exp(-np.clip(a,-30,30)))


@lru_cache(maxsize=1)
def load():
    with np.load(MODEL,allow_pickle=False) as z:
        return dict(z)


def infer(trace,shape,prior,weights=None):
    w = load() if weights is None else weights
    x = readings(trace)
    mass,mu = np.clip(network(w,"m",x),-1,1)*SPAN[:2]+MID[:2]
    k = x[0]*145+325
    damage = float(sigmoid(risk_input(x,shape,prior)@w["risk"]))
    # Leave a margin below 8 mm total compression. For high predicted risk,
    # reduce the upper set point throughout closure, lift and transport.
    cap = float(np.clip(min(.0035*k,.77-.22*damage),.50,.76))
    return dict(material=[float(mass),float(mu),float(k)],damage=damage,cap=cap)
