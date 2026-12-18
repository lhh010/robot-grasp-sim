"""Contact-based Panda simulator. No weld or teleport during an episode."""
from __future__ import annotations
from robot_grasp.paths import PROJECT
import argparse
import json
import time

import mujoco as mj
import numpy as np

SCENE = PROJECT / "model" / "workcell.xml"
HOME = np.array([0., -.45, 0., -2.0, 0., 1.55, -.785398])
# The stock hand's +Z points through the fingertips; the site is in the pad plane.
DOWN = np.diag([1., -1., -1.])
START = np.array([.49, -.15])
GOAL = np.array([.52, .18])

class Cell:
    def __init__(self, model=None):
        self.m = model if model is not None else mj.MjModel.from_xml_path(str(SCENE))
        self.d = mj.MjData(self.m)
        self.ik = mj.MjData(self.m)
        self.hand = self.m.body("hand").id
        self.fingers = {self.m.body(n).id for n in ("left_finger", "right_finger")}
        self.jaw_q = [int(self.m.joint(f"finger_joint{i}").qposadr[0]) for i in (1,2)]
        self.cube_geom = self.m.geom("cube_geom").id
        self.cube = self.m.body("cube").id
        self.cube_q = int(self.m.joint("cube_free").qposadr[0])
        self.goal = GOAL.copy()
        self.tcp = np.array([0., 0., .103])
        self.jp = np.zeros((3, self.m.nv))
        self.jr = np.zeros_like(self.jp)
        self.rot = np.empty(3)
        self.target_quat = np.empty(4)
        mj.mju_mat2Quat(self.target_quat, DOWN.reshape(-1))
        self.qquat = np.empty(4)
        self.reset()

    def reset(self, xy=START):
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:7] = HOME
        self.d.qpos[self.jaw_q] = .04
        self.d.qpos[self.cube_q:self.cube_q + 3] = (*xy, .021)
        self.d.ctrl[:7] = HOME
        self.d.ctrl[7] = 255.
        mj.mj_forward(self.m, self.d)

    def solve(self, xyz, q):
        self.ik.qpos[:] = self.d.qpos
        lo, hi = self.m.jnt_range[:7].T
        q = q.copy()
        for _ in range(100):
            self.ik.qpos[:7] = q
            mj.mj_kinematics(self.m, self.ik)
            mj.mj_comPos(self.m, self.ik)
            point = self.ik.xpos[self.hand] + self.ik.xmat[self.hand].reshape(3, 3) @ self.tcp
            e = xyz - point
            mj.mju_negQuat(self.qquat, self.ik.xquat[self.hand])
            mj.mju_mulQuat(self.qquat, self.target_quat, self.qquat.copy())
            mj.mju_quat2Vel(self.rot, self.qquat, 1.)
            if np.linalg.norm(e) < .0004 and np.linalg.norm(self.rot) < .005:
                return q
            mj.mj_jac(self.m, self.ik, self.jp, self.jr, point, self.hand)
            j = np.vstack((self.jp[:, :7], .35 * self.jr[:, :7]))
            dq = j.T @ np.linalg.solve(j @ j.T + .0025 * np.eye(6), np.r_[e, .35*self.rot])
            q = np.clip(q + np.clip(dq, -.15, .15), lo + .004, hi - .004)
        raise RuntimeError(f"IK did not converge at {xyz} (position error {np.linalg.norm(e):.4f}m)")

    def plan(self, start):
        x, y = start
        gx, gy = self.goal
        desc = [
            ("approach", (x, y, .19), 255, 1.3),
            ("lower", (x, y, .024), 255, 1.0),
            ("close", (x, y, .024), 0, .65),
            ("lift", (x, y, .19), 0, 1.0),
            ("carry", (gx, gy, .19), 0, 1.3),
            ("place", (gx, gy, .027), 0, 1.0),
            ("release", (gx, gy, .027), 255, .65),
            ("retreat", (gx, gy, .19), 255, .9),
        ]
        q = HOME.copy()
        result = []
        for name, xyz, grip, duration in desc:
            # Cartesian waypoints, solved in order to keep IK on one branch.
            if result:
                path = np.linspace(previous, xyz, 21)[1:]
            else:
                path = [np.array(xyz)]
            qs = [q.copy()]
            for point in path:
                q = self.solve(point, q)
                qs.append(q)
            result.append((name, np.array(qs), grip, duration))
            previous = xyz
        return result

    def contacts(self):
        bodies = set()
        for k in range(self.d.ncon):
            a, b = self.d.contact[k].geom
            if a == self.cube_geom:
                bodies.add(self.m.geom_bodyid[b])
            if b == self.cube_geom:
                bodies.add(self.m.geom_bodyid[a])
        return self.fingers <= bodies

    def episode(self, start=START, viewer=None):
        if viewer is None:
            self.reset(start)
        else:
            with viewer.lock():
                self.reset(start)
        plan = self.plan(start)
        peak, bilateral, released = 0., False, False
        for name, qs, grip, duration in plan:
            count = round(duration/self.m.opt.timestep)
            for i in range(count):
                if viewer is not None and not viewer.is_running():
                    return None
                t = (i+1)/count
                s = t*t*(3-2*t)*(len(qs)-1)
                k = min(int(s), len(qs)-2)
                alpha = s-k
                if viewer is None:
                    self.advance(qs[k]*(1-alpha)+qs[k+1]*alpha, grip)
                else:
                    with viewer.lock():
                        self.advance(qs[k]*(1-alpha)+qs[k+1]*alpha, grip)
                    if i % 8 == 0:
                        viewer.sync()
                        time.sleep(self.m.opt.timestep * 8)
                peak = max(peak, float(self.d.xpos[self.cube, 2]))
                if name in ("lift", "carry") and self.d.xpos[self.cube, 2] > .075:
                    bilateral |= self.contacts()
                if name == "release" and i == count-1:
                    released = not self.contacts() and float(self.d.qpos[self.jaw_q].min()) > .030
        pos = self.d.xpos[self.cube].copy()
        speed = float(np.linalg.norm(self.d.qvel[-6:-3]))
        error = float(np.linalg.norm(pos[:2] - self.goal))
        return dict(success=bool(peak > .12 and bilateral and released and error < .035 and
                                 abs(pos[2] - .020) < .005 and speed < .03),
                    peak_m=round(peak, 4), final_xy_error_m=round(error, 4),
                    final_z_m=round(float(pos[2]), 4), bilateral_lift=bool(bilateral),
                    released=bool(released))

    def advance(self, q, grip):
        self.d.ctrl[:7] = q
        self.d.ctrl[7] = grip
        mj.mj_step(self.m, self.d)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--classic", action="store_true", help="original Panda viewer")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if not args.headless and not args.classic:
        from robot_grasp.robots.robot_view import show
        show(seed=args.seed)
        return 0
    cell = Cell()
    if args.headless:
        rng = np.random.default_rng(args.seed)
        scores = []
        for i in range(args.episodes):
            start = START if i == 0 else START + rng.uniform(-.025, .025, 2)
            score = cell.episode(start)
            scores.append(score["success"])
            print(json.dumps({"episode": i+1, **score}), flush=True)
        print(f"Success: {sum(scores)}/{len(scores)}")
        return 0 if all(scores) else 1

    import mujoco.viewer
    from threading import Event
    play = Event()
    print("Press G in the 3D window to run/replay. Close the window to exit.", flush=True)
    def on_key(code):
        if code == ord("G"):
            play.set()
    with mujoco.viewer.launch_passive(cell.m, cell.d, key_callback=on_key) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [.40, 0., .19]
            viewer.cam.distance = 1.55
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -26
        while viewer.is_running():
            if play.wait(.025):
                play.clear()
                score = cell.episode(viewer=viewer)
                if score is not None:
                    print(json.dumps(score), flush=True)
            viewer.sync()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
