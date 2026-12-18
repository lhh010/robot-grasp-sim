"""SO-101 pulse assay: learned 50 Hz controller versus fast guarded residual."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots.continuous_transfer import OUT, TARGET, context, infer, write_json
from robot_grasp.robots.robot_bench import DT
from robot_grasp.so101.slip_stress import FINAL, StressTrial

ITEMS = ("bottle", "mug")
DOSES = (0., .65, 1.)
MODES = ("learned", "fast")
HOLDOUT = tuple(range(4750100, 4750120))


class FastSlipTrial(StressTrial):
    def reset(self, seed, noisy=True):
        super().reset(seed, noisy)
        self.bias = self.peak_bias = 0.
        self.loss_streak = 0
        self.loss_tick = None
        self.desk_hit_in_carry = False

    def closing_effort(self, grip, i):
        effort = super().closing_effort(grip, i)
        if self.mode != "fast" or self.trigger is None:
            return effort
        # Faster incremental correction atop the unchanged 50 Hz learned controller.
        # The assay enables it at its shared handover, even for a zero-dose pulse.
        goal = 0.
        if self.phase == "carry" and min(self.force) > .015:
            goal = .07 * np.clip((self.slip_speed() - .003) / .018, 0., 1.)
            goal *= np.clip((.81 - max(self.force)) / .13, 0., 1.)
        self.bias += np.clip(goal - self.bias, -.02, .01)
        self.peak_bias = max(self.peak_bias, self.bias)
        return max(effort - self.bias, -.65)

    def measure(self):
        super().measure()
        if self.trigger is None or self.phase != "carry":
            return
        if self.loss_tick is None:
            self.loss_streak = self.loss_streak + 1 if max(self.force) < .015 else 0
            if self.loss_streak == 10:
                self.loss_tick = self.ind - self.trigger - 9
        if not self.desk_hit_in_carry:
            desk = self.m.geom("desk").id
            wrench = np.empty(6)
            for j, c in enumerate(self.d.contact):
                if desk not in c.geom or not any(g in self.parts for g in c.geom) or c.efc_address < 0:
                    continue
                mj.mj_contactForce(self.m, self.d, j, wrench)
                if wrench[0] > .01:
                    self.desk_hit_in_carry = True
                    break

    def assay(self, action, mode, dose):
        row = super().assay(action, mode, dose)
        row.update(first_both_fingers_lost_ms=(None if self.loss_tick is None
                                              else round(1000 * DT * self.loss_tick, 3)),
                   loaded_desk_contact_in_carry=self.desk_hit_in_carry,
                   peak_fast_effort_N=float(self.peak_bias))
        return row


def run_case(job):
    item, seed = job
    e = FastSlipTrial(TARGET, item)
    e.reset(seed)
    o = e.observe()
    with np.load(OUT / "actors.npz", allow_pickle=False) as f:
        action = infer(context(TARGET, item, o["pick_xy_m"], o["yaw_deg"]), dict(f), "adapt_15")
    rows = []
    for dose in DOSES:
        for mode in MODES:
            e.reset(seed)
            rows.append(e.assay(action, mode, dose))
    assert len({(r["eligible"], r["prefix"], r["pulse_start_s"]) for r in rows}) == 1
    assert len({tuple(r["action"]) for r in rows}) == 1
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("development", "holdout"), default="holdout")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    seeds = FINAL if args.split == "development" else HOLDOUT
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for batch in pool.map(run_case, [(item, s) for item in ITEMS for s in seeds])
                for r in batch]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, rows)


if __name__ == "__main__":
    main()
