"""Verify actual SO-101 mug grip footprint when translating the pick."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots.continuous_transfer import OUT, TARGET, context, infer, write_json
from robot_grasp.so101.fast_slip import FastSlipTrial
from robot_grasp.robots.robot_bench import DT

PILOT = tuple(range(4900100, 4900106))
OFFSETS_MM = (0, -8, 8, -16, 16, 22, 28, 34)
AUDIT = tuple(range(4900200, 4900212))
AUDIT_OFFSETS = (0, 22, 28)
PARTS = ("body", "handle")
WINDOW = 30


def part_label(body, handle):
    total = body + handle
    if total == 0:
        return "none"
    if handle / total >= .8:
        return "handle"
    if body / total >= .8:
        return "body"
    return "mixed"


class FootprintTrial(FastSlipTrial):
    shift_mm = 0

    def reset(self, seed, noisy=True):
        super().reset(seed, noisy)
        self.frames = deque(maxlen=WINDOW)
        self.pre_handover = None
        self.handle_steps = {}
        self.estimated_yaw = self.observe()["yaw_deg"]

    def plan(self):
        theta = np.deg2rad(self.estimated_yaw)
        dx, dy = self.shift_mm / 1000. * np.array([np.cos(theta), np.sin(theta)])
        yield from super().plan(pick_shift=(float(dx), float(dy)))

    def measure(self):
        super().measure()
        if self.phase not in ("lower", "close", "lift", "carry") or self.trigger is not None:
            return
        m, d = self.m, self.d
        frame = []
        wrench = np.empty(6)
        rot = d.xmat[self.body].reshape(3, 3)
        for j, c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            a, b = map(int, c.geom)
            if b in self.parts:
                a, b = b, a
            if a not in self.parts or int(m.geom_bodyid[b]) not in self.arm.fingers:
                continue
            mj.mj_contactForce(m, d, j, wrench)
            if wrench[0] <= .01:
                continue
            name = m.geom(a).name
            k = self.arm.fingers.index(int(m.geom_bodyid[b]))
            local = 1000 * rot.T @ (c.pos - d.xpos[self.body])
            frame.append((k, "handle" if name.startswith("mug_handle_") else "body",
                          float(wrench[0] * DT), a, name, local.tolist()))
        touched = {k for k, part, *_ in frame if part == "handle"}
        if touched:
            counts = self.handle_steps.setdefault(self.phase, [0, 0, 0])
            for k in touched:
                counts[k] += 1
            counts[2] += len(touched) == 2
        if self.phase == "carry":
            self.frames.append(frame)

    def mark_prefix(self):
        super().mark_prefix()
        impulse = [{part: 0. for part in PARTS} for _ in range(2)]
        geoms = [set(), set()]
        boxes = [[], []]
        for frame in self.frames:
            for k, part, val, gid, name, p in frame:
                impulse[k][part] += val
                geoms[k].add((gid, name))
                boxes[k].append(p)
        self.pre_handover = dict(
            frames=len(self.frames),
            fingers=[dict(label=part_label(i["body"], i["handle"]), impulse_Ns=i,
                          object_geoms=sorted(geoms[k]),
                          local_min_mm=[] if not boxes[k] else np.min(boxes[k], axis=0).tolist(),
                          local_max_mm=[] if not boxes[k] else np.max(boxes[k], axis=0).tolist())
                     for k, i in enumerate(impulse)],
            steps_two_handle=sum({k for k, part, *_ in frame if part == "handle"} == {0, 1}
                                 for frame in self.frames))


def run_case(job):
    seed, shifts, doses = job
    e = FootprintTrial(TARGET, "mug")
    e.reset(seed)
    o = e.observe()
    with np.load(OUT / "actors.npz", allow_pickle=False) as actors:
        a = infer(context(TARGET, "mug", o["pick_xy_m"], o["yaw_deg"]),
                  dict(actors), "adapt_15")
    rows = []
    for s in shifts:
        pair = []
        for d in doses:
            e.reset(seed)
            e.shift_mm = s
            result = e.assay(a, "learned", d)
            pair.append(dict(result, pick_shift_mm=s, footprint=e.pre_handover,
                             handle_steps_before_handover=e.handle_steps))
        assert len({(r["eligible"], r["prefix"], r["pulse_start_s"]) for r in pair}) == 1
        rows.extend(pair)
    return rows


def execute(seeds, shifts, doses, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [r for batch in pool.map(run_case, [(s, shifts, doses) for s in seeds]) for r in batch]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("pilot", "audit"), default="pilot")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", default=4, type=int)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seeds, offsets = (PILOT, OFFSETS_MM) if args.split == "pilot" else (AUDIT, AUDIT_OFFSETS)
    write_json(args.out, execute(seeds, offsets, (0.,), args.workers))


if __name__ == "__main__":
    main()
