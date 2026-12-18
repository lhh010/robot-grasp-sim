"""Paired evaluation of tactile policies with matched sensor error sequences."""
from robot_grasp.paths import DATA_DIR
import argparse
import json

import numpy as np

from robot_grasp.tactile.sensors import ROBUST, MODEL, PROFILES, SensorCarry, network
from robot_grasp.tactile.tactile import Start, SCENES
from robot_grasp.core.train_ppo import WEIGHTS

POLICIES = ("feedback", "filtered", "robust")


def configure(env, seed, profile, policy):
    scale, delay = PROFILES[profile]
    env.strategy = policy
    env.settings = (seed+1000000, scale, delay, policy != "feedback")


def compare_group(env, bank, policy, profile):
    net = network(ROBUST if policy == "robust" else MODEL)
    rows = []
    for checkpoint in bank:
        configure(env, checkpoint.seed, profile, policy)
        result = checkpoint.finish(env, lambda x: net.forward(x)[0])
        result.update(policy=policy, profile=profile, seed=checkpoint.seed,
                      hard=checkpoint.hard, ready=checkpoint.ready, packets=env.packets)
        rows.append(result)
    print(profile, policy, sum(r["success"] for r in rows), "/", len(rows), flush=True)
    return rows


def check(seed, count, paths=(WEIGHTS, MODEL, ROBUST)):
    for path in paths:
        with np.load(path, allow_pickle=False) as w:
            start = int(w["seed"])
            size = int(w["bank_size" if path == WEIGHTS else "count"])
            if seed < start+size and seed+count > start:
                raise ValueError("Evaluation seeds overlap training")


def save(rows):
    summary = {}
    for profile in PROFILES:
        summary[profile] = {}
        for policy in POLICIES:
            group = [r for r in rows if r["profile"] == profile and r["policy"] == policy]
            summary[profile][policy] = dict(n=len(group), success=sum(r["success"] for r in group),
                damage=sum(r["broken"] for r in group), lost=sum(r["lost"] for r in group),
                ready=sum(r["ready"] for r in group))
    data = dict(summary=summary, profiles=PROFILES,
                packet_fields=["left_N", "right_N", "shear_N", "compression_mm", "gap_mm"],
                trace_fields=["end_s", "target_N", "left_N", "right_N", "shear_N_before",
                              "compression_mm", "drift_mm", "offset_mm", "down_N"], rows=rows)
    (DATA_DIR / "sensor_results.json").write_text(json.dumps(data, separators=(",",":")), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    for flag in ("compare", "headless", "smoke"):
        mode.add_argument("--"+flag, action="store_true")
    p.add_argument("--seed", type=int, default=62000)
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--scene", choices=SCENES, default="both")
    p.add_argument("--profile", choices=PROFILES, default="mixed")
    p.add_argument("--policy", choices=POLICIES, default="robust")
    p.add_argument("--hard", action="store_true")
    a = p.parse_args()
    if a.seed < 0 or a.episodes < 1:
        p.error("invalid seed or episode count")
    if a.compare:
        check(a.seed, a.episodes)
        env = SensorCarry(scene=a.scene)
        bank = [Start(env, a.seed+i, i%2 == 0) for i in range(a.episodes)]
        rows = []
        for policy in POLICIES:
            for profile in PROFILES:
                rows.extend(compare_group(env, bank, policy, profile))
        save(rows)
        from robot_grasp.tactile.sensor_report import render
        render()
    elif a.headless:
        env = SensorCarry(a.hard, a.scene)
        configure(env, a.seed, a.profile, a.policy)
        net = network(ROBUST if a.policy == "robust" else MODEL)
        env.feedback = lambda x: net.forward(x)[0]
        env.prepare(np.random.default_rng(a.seed))
        list(env.run())
        print(json.dumps(dict(env.score, policy=a.policy, profile=a.profile, packets=env.packets)))
    else:
        from robot_grasp.core.lab_view import show
        show(a.policy, a.seed, .55, a.smoke, a.hard, elastic=True, scene=a.scene,
             profile=a.profile)


if __name__ == "__main__":
    main()
