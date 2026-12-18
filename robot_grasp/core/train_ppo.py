"""Small CPU PPO implementation with NumPy and on-policy MuJoCo rollouts."""
from robot_grasp.paths import DATA_DIR, WEIGHTS_DIR
import argparse
import json

import numpy as np

from robot_grasp.core.elastic import Elastic, Probe

WEIGHTS = WEIGHTS_DIR / "elastic_ppo.npz"


def force(z):
    return float(.59 + .20*np.tanh(z))


class Net:
    def __init__(self, rng):
        self.params = [rng.normal(0, .32, (5, 12)), np.zeros(12),
                       rng.normal(0, .025, 12), np.zeros(1)]
        self.m = [np.zeros_like(w) for w in self.params]
        self.v = [np.zeros_like(w) for w in self.params]
        self.t = 0

    def forward(self, x):
        w, b, u, c = self.params
        h = np.tanh(x @ w + b)
        return h @ u + c[0], h

    def step(self, x, h, grad, lr):
        dh = grad[:, None]*self.params[2]*(1-h*h)
        grads = [x.T @ dh, dh.sum(axis=0), h.T @ grad, np.array([grad.sum()])]
        self.t += 1
        for w, m, v, g in zip(self.params, self.m, self.v, grads):
            m *= .9
            m += .1*g
            v *= .999
            v += .001*g*g
            w -= lr*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)


def load_actor(path=WEIGHTS):
    net = Net(np.random.default_rng(0))
    with np.load(path, allow_pickle=False) as f:
        net.params = [f[f"p{i}"] for i in range(4)]
    return lambda x: force(net.forward(x)[0])


def rollout(env, probe, actor, critic, rng, sigma):
    probe.restore(env)
    steps = []
    for name, qs, index in probe.tail:
        if index is not None:
            x = env.observe(index)
            mean = actor.forward(x)[0]
            z = rng.normal(mean, sigma)
            env.target = force(z)
            value = critic.forward(x)[0]
            steps.append([x, z, mean, value, -.10*(env.target-.39)/.4])
        list(env.segment(name, qs))
        if env.broken or env.lost:
            break
    ok = env.evaluate()["success"]
    steps[-1][-1] += (2. if ok else -2.) - .25*min(env.max_mm/8, 1.)
    return steps, ok


def advantages(steps, gamma=.99, lam=.95):
    gae = next_value = 0.
    out = []
    for x, z, mean, value, reward in reversed(steps):
        gae = reward + gamma*next_value - value + gamma*lam*gae
        out.append((x, z, mean, gae, gae+value))
        next_value = value
    return out


def update(actor, critic, batch, sigma, actor_lr=.009):
    x, z, old, adv, returns = map(np.array, zip(*batch))
    adv = (adv-adv.mean())/(adv.std()+1e-8)
    for _ in range(6):
        mean, h = actor.forward(x)
        # Same tanh transform in both policies, so the Jacobian cancels.
        log_ratio = ((z-old)**2-(z-mean)**2)/(2*sigma**2)
        ratio = np.exp(log_ratio)
        if np.mean(ratio-1-log_ratio) > .035:
            break
        active = np.where(adv > 0, ratio < 1.2, ratio > .8)
        grad = -active.astype(float)*adv*ratio*(z-mean)/(sigma**2*len(x))
        actor.step(x, h, grad, actor_lr)
    for _ in range(8):
        v, h = critic.forward(x)
        critic.step(x, h, (v-returns)/len(x), .018)


def train(seed, updates, size):
    rng = np.random.default_rng(seed)
    actor, critic = Net(rng), Net(rng)
    env = Elastic()
    bank = []
    for i in range(3*size):
        p = Probe(env, seed+i, i % 2 == 0)
        if not p.values["broken"]:
            bank.append(p)
    print("usable probes", len(bank), flush=True)
    log = []
    for epoch in range(updates):
        batch = []
        sigma = .48 - .28*epoch/max(updates-1, 1)
        wins = total = 0
        for j in rng.choice(len(bank), size, replace=False):
            steps, ok = rollout(env, bank[j], actor, critic, rng, sigma)
            wins += ok
            total += sum(s[-1] for s in steps)
            batch.extend(advantages(steps))
        update(actor, critic, batch, sigma)
        log.append(dict(update=epoch+1, successes=wins, episodes=size,
                        reward=round(total/size, 5), decisions=len(batch)))
        print(log[-1], flush=True)
    np.savez(WEIGHTS, seed=seed, bank_size=3*size,
             **{f"p{i}": p for i, p in enumerate(actor.params)})
    (DATA_DIR / "ppo_training.json").write_text(json.dumps(dict(seed=seed, probes=len(bank),
        history=log), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17000)
    parser.add_argument("--updates", type=int, default=24)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.seed < 0 or args.updates < 1 or args.batch < 2:
        parser.error("Require seed >= 0, updates >= 1, batch >= 2")
    train(args.seed, args.updates, args.batch)
