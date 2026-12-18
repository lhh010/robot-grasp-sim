"""Reproduce the contact order for two SO-101 bottles from development."""
import json

import mujoco as mj
import numpy as np

from robot_grasp.robots.continuous_transfer import OUT, context, infer
from robot_grasp.so101.hover_reachability import HoverTrial
from robot_grasp.robots.robot_bench import DT


class TraceTrial(HoverTrial):
    def reset(self, seed, noisy=False):
        super().reset(seed, noisy)
        self.frames = []

    def measure(self):
        super().measure()
        if self.phase != "carry":
            return
        m, d = self.m, self.d
        desk = m.geom("desk").id
        matrix = d.xmat[self.arm.hand].reshape(3, 3)
        local = matrix.T @ (d.xpos[self.body] - d.xpos[self.arm.hand]) - self.arm.tcp
        contacts = []
        wrench = np.empty(6)
        for idx, c in enumerate(d.contact):
            a, b = map(int, c.geom)
            if b in self.parts:
                a, b = b, a
            ba, bb = map(int, m.geom_bodyid[[a, b]])
            if a in self.parts:
                if bb in self.arm.fingers:
                    continue
                kind = "desk" if b == desk else "collision" if bb != 0 else None
            else:
                kind = "collision" if m.body_weldid[ba] != m.body_weldid[bb] else None
            if kind is not None:
                mj.mj_contactForce(m, d, idx, wrench)
                contacts.append(dict(kind=kind, geoms=[a, b],
                                     bodies=[m.body(ba).name, m.body(bb).name],
                                     normal_N=float(wrench[0]),
                                     active=c.efc_address >= 0, separation_m=float(c.dist)))
        # Contact, constraint force and derived poses are from dynamics, before integration.
        self.frames.append(dict(t_s=round(d.time-DT, 3), finger_N=self.force.tolist(),
                                object_in_jaw_frame_mm=(local * 1000).tolist(),
                                contacts=contacts))


def run(seed, policy):
    plain, traced = [t("so101", "bottle") for t in (HoverTrial, TraceTrial)]
    for trial in (plain, traced):
        trial.reset(seed, True)
        trial.policy = policy
    sensed = plain.observe()
    with np.load(OUT / "actors.npz", allow_pickle=False) as actors:
        action = infer(context("so101", "bottle", sensed["pick_xy_m"], sensed["yaw_deg"]),
                       dict(actors), "adapt_15")
    outcome = traced.evaluate(action)
    assert outcome == plain.evaluate(action), "measurement perturbed simulation"
    frames = traced.frames
    lost_both = next((r for i, r in enumerate(frames)
                      if i+10 <= len(frames) and
                      all(max(x["finger_N"]) < .01 for x in frames[i:i+10])), None)
    first_desk = next((r for r in frames if any(c["kind"] == "desk" and c["normal_N"] > .01
                                               for c in r["contacts"])), None)
    first_collision = next((r for r in frames if any(c["kind"] == "collision"
                                                    for c in r["contacts"])), None)
    return dict(seed=seed, policy=policy, reason=outcome["reason"],
                first_sustained_loss_of_both_fingers=lost_both,
                first_loaded_object_desk=first_desk, first_benchmark_collision=first_collision)


if __name__ == "__main__":
    print(json.dumps([run(4500101, "lower"), run(4500301, "lower"),
                      run(4500101, "bottle_adapted")], indent=2))
