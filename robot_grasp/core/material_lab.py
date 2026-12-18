"""Evaluate all controllers on matched spring-pad objects, or run the 3D demo."""
from robot_grasp.paths import DATA_DIR
import argparse
import json

import numpy as np

from robot_grasp.core.elastic import Elastic, Probe, POLICIES
from robot_grasp.core.train_ppo import WEIGHTS, load_actor


def summarize(rows):
    return dict(n=len(rows), success=sum(r["success"] for r in rows),
                damage=sum(r["broken"] for r in rows),
                lost=sum(r["lost"] for r in rows),
                mean_peak_N=round(float(np.mean([r["peak_N"] for r in rows])), 4),
                mean_max_mm=round(float(np.mean([r["max_mm"] for r in rows])), 3))


def evaluate(env, probes, strategy):
    rows = []
    for p in probes:
        row = p.finish(env, strategy)
        row.update(seed=p.seed, hard=p.hard)
        rows.append(row)
    print("hard" if probes[0].hard else "normal", strategy, summarize(rows), flush=True)
    return rows


def check_seeds(seed, n):
    with np.load(WEIGHTS, allow_pickle=False) as data:
        start = int(data["seed"])
        end = start + int(data["bank_size"])
    if seed < end and seed+2*n > start:
        raise ValueError("Choose test seeds outside the PPO training bank")


def save(rows):
    report = {}
    for hard in (False, True):
        group = "hard" if hard else "normal"
        report[group] = {s: summarize([r for r in rows if r["policy"] == s and r["hard"] == hard])
                         for s in POLICIES}
    (DATA_DIR / "elastic_results.json").write_text(json.dumps(dict(summary=report, episodes=rows),
                                                    indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", action="store_true")
    mode.add_argument("--headless", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--policy", choices=POLICIES, default="ppo")
    parser.add_argument("--seed", type=int, default=21000)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--hard", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("Require episodes >= 1 and seed >= 0")
    if args.compare:
        n = args.episodes
        check_seeds(args.seed, n)
        env = Elastic()
        env.actor = load_actor()
        rows = []
        for hard in (False, True):
            probes = [Probe(env, args.seed+int(hard)*n+i, hard) for i in range(n)]
            for strategy in POLICIES:
                rows.extend(evaluate(env, probes, strategy))
        save(rows)
        from robot_grasp.core.report import render
        render()
    elif args.headless:
        env = Elastic(args.hard)
        if args.policy == "ppo":
            env.actor = load_actor()
        env.strategy = args.policy
        rows = []
        for i in range(args.episodes):
            env.prepare(np.random.default_rng(args.seed+i))
            list(env.run())
            print(json.dumps(env.score), flush=True)
            rows.append(env.score)
        print(summarize(rows))
    else:
        from robot_grasp.core.lab_view import show
        show(args.policy, args.seed, .55, args.smoke, args.hard, elastic=True)


if __name__ == "__main__":
    main()
