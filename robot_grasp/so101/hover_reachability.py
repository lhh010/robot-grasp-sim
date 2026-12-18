"""Opt-in SO-101 hover/lift fallback benchmark against the stock v0.22 plan."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
from pathlib import Path

import numpy as np

from robot_grasp.robots.continuous_control import ContinuousTrial
from robot_grasp.robots.continuous_transfer import ITEMS, OUT, context, infer
from robot_grasp.robots.robot_bench import fixture

POLICIES = ("stock", "lower", "bottle_adapted")
PHASES = ("approach", "lower", "close", "lift", "carry", "place", "release", "retreat")
HEIGHTS = (.149, .139, .129)


class HoverTrial(ContinuousTrial):
    def reset(self, seed, noisy=False):
        super().reset(seed, noisy)
        self.selected_hover_m = .159
        self.first_ik_stage = self.final_ik_stage = None
        self.first_collision_stage = None
        self.carry_object_desk = False

    def _plan_checked(self, **kwargs):
        path = []
        self.final_ik_stage = None
        try:
            for block in super().plan(**kwargs):
                path.append(block)
        except ValueError as exc:
            if str(exc).startswith("IK at"):
                self.final_ik_stage = PHASES[len(path)]
            raise
        return path

    def plan(self):
        try:
            nominal = self._plan_checked()
        except ValueError as first:
            self.first_ik_stage = first_stage = self.final_ik_stage
            if self.policy == "stock" or first_stage not in ("approach", "lift"):
                raise
            # Preserve the controller and its inputs; tune motion only after nominal IK fails.
            slower = self.policy == "bottle_adapted" and self.item == "bottle"
            for z in HEIGHTS:
                try:
                    candidate = self._plan_checked(hover=z, pick_lift=z,
                                                  carry_s=2.5 if slower else 1.5,
                                                  place_clearance=.017 if slower else .007)
                except ValueError:
                    if self.final_ik_stage is None:
                        raise
                else:
                    self.selected_hover_m = z
                    yield from candidate
                    return
            self.final_ik_stage = first_stage
            raise first
        else:
            yield from nominal

    def measure(self):
        super().measure()
        if self.first_collision_stage is None and self.collision:
            self.first_collision_stage = self.phase
        if self.phase == "carry" and not self.carry_object_desk:
            desk = self.m.geom("desk").id
            self.carry_object_desk = any(
                c.efc_address >= 0 and desk in c.geom and any(g in self.parts for g in c.geom)
                for c in self.d.contact
            )

    def evaluate(self, action, *, feedback=True):
        row = super().evaluate(action, feedback=feedback)
        return dict(row, policy=self.policy, selected_hover_m=self.selected_hover_m,
                    first_ik_stage=self.first_ik_stage, final_ik_stage=self.final_ik_stage,
                    first_collision_stage=self.first_collision_stage,
                    carry_object_desk=self.carry_object_desk)


def corner_seeds(start, count):
    def is_corner(seed):
        xy, yaw = fixture(seed)
        dx, dy, dh = np.random.default_rng([seed, 19]).uniform(-1, 1, 3) * [.005, .005, 10.]
        x, y = xy + (dx, dy)
        return x > .402 and y < -.132 and yaw + dh > 9.

    return list(islice((seed for seed in range(start, start + 10000) if is_corner(seed)), count))


def cases(split):
    if split == "development":
        normal, edge, count = 4500100, 4500200, 6
    else:
        normal, edge, count = 4600100, 4600200, 20
    return [(group, seed, item) for group, seeds in
            (("ordinary", range(normal, normal + count)), ("corner", corner_seeds(edge, count)))
            for seed in seeds for item in ITEMS]


def run_case(case):
    group, seed, item = case
    trial = HoverTrial("so101", item)
    trial.reset(seed, True)
    sensed = trial.observe()
    with np.load(OUT / "actors.npz", allow_pickle=False) as actors:
        a = infer(context("so101", item, sensed["pick_xy_m"], sensed["yaw_deg"]),
                  dict(actors), "adapt_15")
    rows = []
    for policy in POLICIES:
        trial.reset(seed, True)
        trial.policy = policy
        rows.append(dict(trial.evaluate(a), group=group))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "holdout"), default="holdout")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for batch in pool.map(run_case, cases(args.split)) for row in batch]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
