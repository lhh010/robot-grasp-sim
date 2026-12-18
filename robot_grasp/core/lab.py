"""Precision manipulation lab. All distances in metres, angles in degrees."""
from robot_grasp.paths import WEIGHTS_DIR
import argparse
import json

import mujoco as mj
import numpy as np

from robot_grasp.core.grasp import Cell, DOWN, GOAL, HOME, SCENE, START

TASKS = ("cube", "rotate", "fragile", "adaptive")
MODEL = WEIGHTS_DIR / "slip_tree.json"
LIMIT = .85  # simulated damage threshold, per finger in N
TARGET = .55


def rotation(yaw, pitch=0, roll=0):
    z, y, x = np.radians([yaw, pitch, roll])
    a, b, c = np.cos([z, y, x])
    u, v, w = np.sin([z, y, x])
    return np.array([[a*b, a*v*w-u*c, a*v*c+u*w],
                     [u*b, u*v*w+a*c, u*v*c-a*w], [-v, b*w, b*c]])


def quat(yaw):
    h = np.radians(yaw)/2
    return np.array([np.cos(h), 0., 0., np.sin(h)])


class Lab(Cell):
    def __init__(self, task, hard=False, spec=None):
        self.task = task
        self.hard = hard
        self.delicate = task in ("fragile", "adaptive")
        self.angle = 30 if task == "rotate" else 0
        if spec is None:
            spec = mj.MjSpec.from_file(str(SCENE))
        obj = spec.geom("cube_geom")
        if task == "rotate":
            obj.size[:] = [.043, .018, .02]
            obj.rgba[:] = [.16, .65, 1, 1]
            goal = spec.site("Goal")
            goal.size[:2] = [.055, .030]
            goal.quat[:] = quat(self.angle)
            for sign in (-1, 1):
                for dx, dy, sx, sy in ((.058, 0, .003, .036), (0, .033, .055, .003)):
                    offset = rotation(self.angle) @ [sign*dx, sign*dy, .005]
                    spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX,
                        size=[sx, sy, .005], pos=offset + np.r_[GOAL, 0],
                        quat=quat(self.angle), rgba=[.14, .67, .52, 1])
        elif self.delicate:
            obj.rgba[:] = [1, .37, .57, 1]
        super().__init__(spec.compile())
        self.ids = [self.m.body(side+"_finger").id for side in ("left", "right")]
        self.contact_owner = self.m.geom_bodyid.copy()
        self.wrench = np.empty(6)
        self.inertia = self.m.body_inertia[self.cube].copy()

    def prepare(self, rng, target=TARGET, policy=None):
        self.start = START + rng.uniform(-.02, .02, 2)
        self.policy = policy
        self.slip = None
        if self.task == "adaptive":
            mass = rng.uniform(.105 if self.hard else .035, .13)
            self.m.body_mass[self.cube] = mass
            self.m.body_inertia[self.cube] = self.inertia * (mass/.025)
            self.m.geom_friction[self.cube_geom, 0] = rng.uniform(1.05, 1.2 if self.hard else 1.5)
            mj.mj_setConst(self.m, self.d)
        self.yaw = rng.uniform(-40, -10) if self.task == "rotate" else 0
        self.reset(self.start)
        self.d.qpos[self.cube_q+3:self.cube_q+7] = quat(self.yaw)
        mj.mj_forward(self.m, self.d)
        if self.delicate:
            self.m.geom_rgba[self.cube_geom] = [1, .37, .57, 1]
        self.target = target
        self.cmd = 255.
        self.force = np.zeros(2)
        self.peak_force = self.peak = self.tilt = 0.
        self.bilateral = self.released = self.broken = False
        self.phase = "ready"
        self.history = []
        self.score = None

    def trajectory(self, pick_height=.024, approach_time=1.5):
        a, b = self.yaw, self.angle
        x, y = self.start
        if self.task == "adaptive":
            # Compensate measured static wrist deflection before probing.
            x += .0034
            y -= .0009
        gx, gy = self.goal
        pick = (x, y, pick_height, a, 0, 0)
        drop = (gx, gy, .027, b, 0, 0)
        stages = [
            ("approach", (x, y, .17, a, 0, 0), approach_time),
            ("lower", pick, 1.), ("close", pick, 1.8 if self.task == "adaptive" else 1.2)]
        if self.task == "adaptive":
            probe = (x, y, pick_height+.004, a, 0, 0)
            stages += [("probe", probe, .36), ("adjust", probe, .4)]
        stages.append(("lift", (x, y, .17, a, 0, 0), 1.))
        if self.task == "rotate":
            stages.append(("tilt", (.46, 0, .19, (a+b)/2, 15, 18), 1.35))
        stages += [("carry", (gx, gy, .17, b, 0, 0), 1.5),
                   ("place", drop, 1.), ("release", drop, .8),
                   ("retreat", (gx, gy, .17, b, 0, 0), .95)]
        q = HOME.copy()
        previous = None
        for name, pose, duration in stages:
            path = [q]
            if pose != previous:
                points = [np.array(pose)] if previous is None else np.linspace(previous, pose, 31)[1:]
                for p in points:
                    mj.mju_mat2Quat(self.target_quat, (rotation(*p[3:]) @ DOWN).ravel())
                    q = self.solve(p[:3], q)
                    path.append(q)
            else:
                path.append(q)
            previous = pose
            yield name, np.array(path), round(duration/self.m.opt.timestep)

    def measure(self):
        self.force.fill(0)
        for i, contact in enumerate(self.d.contact):
            a, b = contact.geom
            if self.cube_geom not in (a, b):
                continue
            body = self.m.geom_bodyid[b if a == self.cube_geom else a]
            if body in self.ids:
                mj.mj_contactForce(self.m, self.d, i, self.wrench)
                self.force[self.ids.index(body)] += self.wrench[0]

    def grip(self):
        if self.phase in ("approach", "lower", "release", "retreat"):
            self.cmd = 255.
        elif not self.delicate:
            self.cmd = 0.
        else:
            # Integrate measured normal-force error, limiting closing speed.
            error = self.target - self.force.max()
            rate = np.clip(1800*error, -600, 90) if self.cmd < 155 else 360
            self.cmd = np.clip(self.cmd - rate*self.m.opt.timestep, 0., 255.)
        return self.cmd

    def run(self):
        plan = list(self.trajectory())
        for self.phase, path, n in plan:
            for i in range(1, n+1):
                t = i/n
                s = t*t*(3-2*t)*(len(path)-1)
                k = min(int(s), len(path)-2)
                self.advance(path[k] + (s-k)*(path[k+1]-path[k]), self.grip())
                self.measure()
                self.peak_force = max(self.peak_force, float(self.force.max()))
                if self.delicate and self.peak_force > LIMIT:
                    self.broken = True
                    self.m.geom_rgba[self.cube_geom] = [.8, .03, .03, 1]
                z = float(self.d.xpos[self.cube, 2])
                self.peak = max(self.peak, z)
                if z > .075 and self.phase in ("lift", "carry", "tilt") and self.force.min() > .01:
                    self.bilateral = True
                    self.tilt = max(self.tilt, float(np.degrees(np.arccos(
                        np.clip(self.d.xmat[self.cube, 8], -1, 1)))))
                if i % 10 == 0:
                    self.history.append((self.d.time, *self.force))
                    yield
            if self.phase == "close":
                gap = self.d.xpos[self.hand, 2] - self.d.xpos[self.cube, 2]
            if self.phase == "probe":
                self.slip = float(1000*(self.d.xpos[self.hand, 2] - self.d.xpos[self.cube, 2] - gap))
                if self.policy:
                    self.target = self.policy["low"] if self.slip <= self.policy["split_mm"] else self.policy["high"]
            if self.phase == "release":
                self.released = bool(self.force.max() == 0 and min(self.d.qpos[7:9]) > .03)
        self.phase = "done"
        self.score = self.evaluate()

    def evaluate(self):
        pos = self.d.xpos[self.cube]
        error = float(np.linalg.norm(pos[:2] - self.goal))
        rel = rotation(self.angle).T @ self.d.xmat[self.cube].reshape(3, 3)
        angle = float(np.degrees(np.arccos(np.clip((rel.trace()-1)/2, -1, 1))))
        aligned = self.task != "rotate" or (angle < 6 and self.tilt > 12 and error < .010)
        v = self.d.qvel[self.m.body_dofadr[self.cube]:]
        stable = abs(pos[2]-.020) < .005 and np.linalg.norm(v[:3]) < .03
        success = (self.peak > .12 and self.bilateral and self.released and stable
                   and error < .035 and aligned and not self.broken)
        return dict(task=self.task, success=bool(success), yaw_start_deg=round(self.yaw, 2),
                    peak_m=round(self.peak, 4), bilateral_lift=self.bilateral,
                    released=self.released, stable=bool(stable), error_mm=round(error*1000, 2),
                    angle_error_deg=round(angle, 2), tilt_deg=round(self.tilt, 2),
                    peak_N=round(self.peak_force, 3), broken=self.broken,
                    slip_mm=self.slip, target_N=self.target if self.delicate else None)


def load_policy():
    return json.loads(MODEL.read_text(encoding="utf-8"))


def trials(lab, count, seed, policy=None, target=TARGET):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        lab.prepare(rng, target, policy)
        for _ in lab.run():
            pass
        yield lab.score


def train(count, seed):
    # Supervised decision stump. Label = failure of the low-force rollout.
    lab = Lab("adaptive")
    rows = list(trials(lab, count, seed))
    x = np.array([s["slip_mm"] for s in rows])
    y = np.array([not s["success"] for s in rows])
    if y.all() or not y.any():
        raise ValueError("Training requires both outcomes. Increase --episodes.")
    values = np.unique(x)
    thresholds = (values[:-1]+values[1:])/2
    loss = [int(np.count_nonzero((x > t) != y)) for t in thresholds]
    best = int(np.argmin(loss))
    policy = dict(split_mm=float(thresholds[best]), low=TARGET, high=.73,
                  seed=seed, samples=count, failures=int(y.sum()), errors=loss[best])
    MODEL.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    print(policy)


def compare(count, seed, hard=False):
    policy = load_policy()
    if policy["seed"] == seed:
        raise ValueError("Choose a test seed different from training.")
    lab = Lab("adaptive", hard)
    for name, p in [("fixed", None), ("high after probe", dict(policy, low=policy["high"])),
                    ("learned", policy)]:
        rows = list(trials(lab, count, seed, p))
        print(name, json.dumps(dict(success=sum(s["success"] for s in rows),
              episodes=count, damaged=sum(s["broken"] for s in rows),
              mean_target_N=round(np.mean([s["target_N"] for s in rows]), 4),
              mean_peak_N=round(np.mean([s["peak_N"] for s in rows]), 4))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for flag in ("headless", "train", "compare", "smoke"):
        mode.add_argument("--"+flag, action="store_true")
    parser.add_argument("--task", choices=TASKS, default="rotate")
    parser.add_argument("--hard", action="store_true", help="heavy low-friction adaptive samples")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--force", type=float, default=TARGET, help="fragile target in N")
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else (2026 if args.train else 42)
    n = args.episodes if args.episodes is not None else (64 if args.train else 30 if args.compare else 10)
    if n < 1 or seed < 0 or not 0 < args.force <= 1:
        parser.error("Require episodes >= 1, seed >= 0 and 0 < force <= 1")
    if args.hard and args.train:
        parser.error("--hard is reserved for evaluation")
    if args.train:
        train(n, seed)
    elif args.compare:
        compare(n, seed, args.hard)
    elif args.headless:
        policy = load_policy() if args.task == "adaptive" else None
        success = 0
        for score in trials(Lab(args.task, args.hard), n, seed, policy,
                            args.force if args.task == "fragile" else TARGET):
            print(json.dumps(score), flush=True)
            success += score["success"]
        print(f"Success: {success}/{n}")
        return int(success != n)
    else:
        from robot_grasp.core.lab_view import show
        show(args.task, seed, args.force, args.smoke, args.hard)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
