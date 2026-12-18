"""Replay the original and tactile PPO on identical disturbances."""
from robot_grasp.paths import DATA_DIR
import argparse
import json

import numpy as np

from robot_grasp.tactile.tactile import Carry, Start, MODEL, SCENES, load_feedback
from robot_grasp.core.train_ppo import WEIGHTS


def test_seeds(seed, n):
    for path, count in ((MODEL, "count"), (WEIGHTS, "bank_size")):
        with np.load(path, allow_pickle=False) as f:
            start = int(f["seed"])
            if seed < start+int(f[count]) and seed+n > start:
                raise ValueError("Test seeds overlap training")


def evaluate(env, bank, feedback):
    rows = []
    for scene in SCENES:
        env.scene = scene
        for p in bank:
            row = p.finish(env, feedback)
            row.update(seed=p.seed, hard=p.hard, ready=p.ready)
            rows.append(row)
        print(scene, rows[-1]["policy"], sum(r["success"] for r in rows[-len(bank):]), flush=True)
    return rows


def save(rows):
    summary = {}
    for scene in SCENES:
        summary[scene] = {}
        for policy in ("ppo", "feedback"):
            group = [r for r in rows if r["scene"] == scene and r["policy"] == policy]
            active = [r for r in group if r["ready"]]
            summary[scene][policy] = dict(n=len(group), ready=len(active),
                success=sum(r["success"] for r in group), damage=sum(r["broken"] for r in group),
                lost=sum(r["lost"] for r in group),
                mean_peak_drift_mm=round(float(np.mean([r["peak_drift_mm"] for r in active])), 3) if active else None)
    data = dict(summary=summary, columns=["t_s", "target_N", "left_N", "right_N",
                "shear_N_before", "compression_mm", "drift_mm", "offset_mm", "down_N"], rows=rows)
    (DATA_DIR / "carry_results.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for flag in ("compare", "headless", "smoke"):
        modes.add_argument("--"+flag, action="store_true")
    parser.add_argument("--policy", choices=["feedback", "ppo"], default="feedback")
    parser.add_argument("--scene", choices=SCENES, default="both")
    parser.add_argument("--hard", action="store_true")
    parser.add_argument("--seed", type=int, default=41000)
    parser.add_argument("--episodes", type=int, default=32)
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("Invalid seed or episode count")
    if args.compare:
        test_seeds(args.seed, args.episodes)
        env = Carry()
        bank = [Start(env, args.seed+i, i%2 == 0) for i in range(args.episodes)]
        save(evaluate(env, bank, None)+evaluate(env, bank, load_feedback()))
        from robot_grasp.tactile.carry_report import render
        render()
    elif args.headless:
        env = Carry(args.hard, args.scene)
        env.feedback = load_feedback() if args.policy == "feedback" else None
        env.prepare(np.random.default_rng(args.seed))
        list(env.run())
        print(json.dumps({k:v for k,v in env.score.items() if k != "trace"}))
    else:
        from robot_grasp.core.lab_view import show
        show(args.policy, args.seed, .55, args.smoke, args.hard, elastic=True, scene=args.scene)


if __name__ == "__main__":
    main()
