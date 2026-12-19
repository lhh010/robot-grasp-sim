"""Paired SO-101 contact audit and simulated toe-friction comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.robots import robot_bench
from robot_grasp.so101.mug_rim_contact import OUT, RIM_MM, TARGET, RimTrace, context, infer, summarize, write_json

DEV = (5020100, 5020101)
HOLDOUT = tuple(range(5080100, 5080112))
MODES = ((0, None), (0, 1.8), (RIM_MM, None), (RIM_MM, 1.8))
MIN_CONTACT_N = .005
WINDOW_S = .020


def project_z(force, frame, cup_is_second):
    """Signed normal and sliding forces acting on the cup."""
    signed = 1. if cup_is_second else -1.
    return (float(signed * force[0] * frame[0, 2]),
            float(signed * (force[1:3] @ frame[1:3, 2])))


def utilization(force, dim, coef):
    """Elliptic cone utilization, including torsion/rolling if resolved."""
    mu = np.asarray(coef[:dim-1])
    if dim < 2 or force[0] <= 0 or np.any(mu <= 0):
        return None
    return float(np.linalg.norm(force[1:dim]/mu)/force[0])


class ForceAudit(RimTrace):
    def reset(self, seed, noisy=True):
        super().reset(seed, noisy)
        self.support_frames = []
        self.resolved = set()
        self.toes = tuple(max(np.flatnonzero(self.m.geom_bodyid == k),
                              key=lambda g: self.m.geom_pos[g, 2]) for k in self.arm.fingers)

    def measure(self):
        super().measure()
        if self.phase not in ("carry", "place"):
            return
        m, d = self.m, self.d
        w = np.zeros(6)
        sums = np.zeros((2, 2))
        cones = []
        for i, c in enumerate(d.contact):
            a, b = map(int, c.geom)
            if ((a in self.parts) == (b in self.parts)) or c.efc_address < 0:
                continue
            mug_second = b in self.parts
            cup, jaw = (b, a) if mug_second else (a, b)
            if m.geom_bodyid[jaw] not in self.arm.fingers:
                continue
            finger = self.arm.fingers.index(m.geom_bodyid[jaw])
            mj.mj_contactForce(m, d, i, w)
            if w[0] <= MIN_CONTACT_N:
                continue
            frame = np.asarray(c.frame).reshape(3, 3)
            sums[finger] += project_z(w, frame, mug_second)
            n = int(c.dim)
            cone = utilization(w, n, c.friction)
            if cone is not None:
                cones.append(cone)
            self.resolved.add((str(m.body(m.geom_bodyid[cup]).name), str(m.geom(cup).name),
                               bool(jaw == self.toes[finger]), n, tuple(map(float,c.friction[:n-1]))))
        self.support_frames.append(dict(t_s=self.last_frame["t_s"], phase=self.phase,
            jaw_N=self.force.tolist(), normal_z_N=sums[:,0].tolist(),
            tangential_z_N=sums[:,1].tolist(), max_cone_use=max(cones, default=None)))


def make_trial(mu):
    if mu is None:
        return ForceAudit(TARGET, "mug")
    base_scene = robot_bench.scene
    def changed_scene(arm, item):
        def mount(spec):
            arm.mount(spec)
            for name in arm.fingers:
                toe = max(spec.body(name).geoms, key=lambda g: g.pos[2])
                toe.friction[0] = mu
        return base_scene(replace(arm, mount=mount), item)
    # Only for constructing this experiment's model; no global defaults change.
    with patch.object(robot_bench, "scene", new=changed_scene):
        return ForceAudit(TARGET, "mug")


def one(trial, seed, height, mu, action):
    trial.reset(seed)
    trial.height = height
    result = trial.assay(action, "learned", 0.)
    upright = summarize(list(trial.settle), trial.released)["upright_bottom_supported"]
    e = trial.events
    loss = e.get("first_sustained_bilateral_loss")
    desk = e.get("first_loaded_desk_since_carry")
    opening = e.get("opening")
    airborne_loss = bool(loss and loss["phase"] in ("carry","place") and
                         (not desk or loss["t_s"] < desk["t_s"]) and
                         (not opening or loss["t_s"] < opening["t_s"]))
    window = []
    if airborne_loss:
        t = loss["t_s"]
        window = [x for x in trial.support_frames if 0 < round(t-x["t_s"], 3) <= WINDOW_S]
    return dict(seed=seed, grasp="rim" if height else "body", toe_mu_override=mu,
                reason=result["reason"], collision=result["collision"], peak_N=result["peak_N"],
                clean_upright=bool(upright and result["success"]), contact=trial.rim,
                loss=loss, first_desk=desk, opening=opening, airborne_loss=airborne_loss,
                pre_loss_force_window=window, resolved_contacts=sorted(trial.resolved))


def compare(seed):
    trials = {mu: make_trial(mu) for _, mu in MODES}
    base = trials[None]
    base.reset(seed)
    obs = base.observe()
    with np.load(OUT/"actors.npz", allow_pickle=False) as f:
        action = infer(context(TARGET,"mug",obs["pick_xy_m"],obs["yaw_deg"]),dict(f),"adapt_15")
    return [one(trials[mu],seed,height,mu,action) for height,mu in MODES]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("development", "holdout"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for pair in pool.map(compare, DEV if args.split=="development" else HOLDOUT) for row in pair]
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out/(args.split+".json"), rows)


if __name__ == "__main__":
    main()
