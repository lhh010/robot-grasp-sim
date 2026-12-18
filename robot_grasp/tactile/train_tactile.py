"""Train a residual tactile PPO policy on full simulated carry and release."""
from robot_grasp.paths import DATA_DIR
import argparse
import json

import numpy as np

from robot_grasp.tactile.tactile import Carry, Start, MODEL
from robot_grasp.core.train_ppo import Net, advantages, update


def train(seed, epochs, size):
    rng = np.random.default_rng(seed)
    actor, critic = Net(rng), Net(rng)
    env = Carry()
    bank = [Start(env, seed+i, i%2 == 0) for i in range(3*size)]
    bank = [p for p in bank if p.ready]
    print("Ready at carry", len(bank), flush=True)
    if len(bank) < size:
        raise ValueError("Too few valid carry checkpoints")
    log = []
    for epoch in range(epochs):
        sigma = .62-.32*epoch/max(epochs-1, 1)
        batch = []
        wins = 0
        total = 0.
        for j in rng.choice(len(bank), size, replace=False):
            steps = []

            def sample(x):
                mean = actor.forward(x)[0]
                z = rng.normal(mean, sigma)
                steps.append([x, z, mean, critic.forward(x)[0], 0.])
                return z

            env.scene = rng.choice(["both", "both", "pulse", "shift", "quiet"])
            score = bank[j].finish(env, sample)
            for step, row in zip(steps, score["trace"], strict=True):
                _, target, left, right, shear, mm, drift, _, _ = row
                step[-1] = (-.05*max(0, drift-.2) - .04*max(0, mm-6)
                            - .25*max(0, max(left, right)-.72) - .02*(target-.39))
            ok = score["success"]
            steps[-1][-1] += 2. if ok else -2.
            total += sum(s[-1] for s in steps)
            wins += ok
            batch.extend(advantages(steps, gamma=.995, lam=.97))
        update(actor, critic, batch, sigma)
        log.append(dict(epoch=epoch+1, successes=wins, reward=round(total/size, 4),
                        decisions=len(batch)))
        print(log[-1], flush=True)
    np.savez(MODEL, seed=seed, count=3*size, **{f"p{i}": p for i,p in enumerate(actor.params)})
    (DATA_DIR / "tactile_training.json").write_text(json.dumps(dict(seed=seed, ready=len(bank),
        batch=size, history=log), indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=31000)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=12)
    args = p.parse_args()
    if args.seed < 0 or args.epochs < 1 or args.batch < 2:
        p.error("invalid seed, epochs or batch")
    train(args.seed, args.epochs, args.batch)
