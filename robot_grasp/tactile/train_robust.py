"""Domain-randomized PPO fine-tuning with noisy delayed observations."""
from robot_grasp.paths import DATA_DIR
import argparse
import json
import numpy as np

from robot_grasp.tactile.sensors import SensorCarry, network, ROBUST, MODEL
from robot_grasp.tactile.tactile import Start
from robot_grasp.core.train_ppo import Net, advantages, update


def train(seed=52000, epochs=16, size=12):
    rng = np.random.default_rng(seed)
    actor, critic = network(MODEL), Net(rng)
    # Start with more grip margin before delayed packets arrive.
    actor.params[3] += .72
    env = SensorCarry()
    bank = [Start(env, seed+i, i%2 == 0) for i in range(size*4)]
    bank = [p for p in bank if p.ready]
    print("Ready", len(bank), flush=True)
    history = []
    for epoch in range(epochs):
        sigma = .32-.16*epoch/max(1, epochs-1)
        wins, total, batch = 0, 0., []
        for j in rng.choice(len(bank), size, replace=False):
            steps = []

            def sample(x):
                mean = actor.forward(x)[0]
                z = rng.normal(mean, sigma)
                steps.append([x, z, mean, critic.forward(x)[0], 0.])
                return z

            scale = rng.uniform(.3, 1.8) if rng.random() > .15 else 0.
            env.settings = (int(rng.integers(2**32)), scale, int(rng.integers(4)), True)
            env.scene = rng.choice(["both", "both", "both", "pulse", "shift", "quiet"])
            result = bank[j].finish(env, sample)
            prev = env.base
            for step, row in zip(steps, result["trace"], strict=True):
                _, target, left, right, _, mm, drift, _, _ = row
                step[-1] = (-.065*max(0, drift-.3) - .035*max(0, mm-6)
                            - .36*max(0, max(left, right)-.73) - .20*abs(target-prev))
                prev = target
            ok = result["success"]
            steps[-1][-1] += 3 if ok else -3
            total += sum(s[-1] for s in steps)
            wins += ok
            batch.extend(advantages(steps, gamma=.995, lam=.97))
        update(actor, critic, batch, sigma, actor_lr=.002)
        history.append(dict(epoch=epoch+1, successes=wins, reward=round(total/size, 4),
                            decisions=len(batch)))
        print(history[-1], flush=True)
    np.savez(ROBUST, seed=seed, count=size*4, **{f"p{i}": w for i,w in enumerate(actor.params)})
    (DATA_DIR / "robust_training.json").write_text(json.dumps(dict(seed=seed, ready=len(bank),
        batch=size, history=history), indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=52000)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch", type=int, default=12)
    args = p.parse_args()
    if args.seed < 0 or args.epochs < 1 or args.batch < 2:
        p.error("invalid seed, epochs or batch")
    train(args.seed, args.epochs, args.batch)
