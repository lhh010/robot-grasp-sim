"""Matched carry tests with a moving internal mass and a transient external load."""
from robot_grasp.paths import WEIGHTS_DIR
import numpy as np
import mujoco as mj

from robot_grasp.core.elastic import Elastic
from robot_grasp.core.train_ppo import Net, load_actor

MODEL = WEIGHTS_DIR / "tactile_ppo.npz"
SCENES = ("quiet", "pulse", "shift", "both")
PERIOD = 25  # 50 ms at 500 Hz


def load_feedback():
    net = Net(np.random.default_rng(0))
    with np.load(MODEL, allow_pickle=False) as weights:
        net.params = [weights[f"p{i}"] for i in range(4)]
    return lambda x: net.forward(x)[0]


class Carry(Elastic):
    def __init__(self, hard=False, scene="both", spec=None):
        super().__init__(hard, ballast=True, spec=spec)
        self.scene = scene
        self.actor = load_actor()
        self.strategy = "ppo"
        self.feedback = None
        self.slider = self.m.body("ballast").id
        self.shift_q = self.m.joint("shift").qposadr[0]

    def prepare(self, rng, target=None, policy=None):
        self.m.qpos_spring[self.shift_q] = 0.
        super().prepare(rng)
        m = self.m
        self.fraction = .30
        slider_mass = self.mass*self.fraction
        m.body_mass[self.slider] = slider_mass
        m.body_inertia[self.slider] = .4*slider_mass*.004**2
        m.body_mass[self.cube] -= slider_mass
        m.body_inertia[self.cube] = self.inertia*(m.body_mass[self.cube]/.025)
        mj.mj_setConst(m, self.d)
        self.reset(self.start)
        self.shift_time = rng.uniform(.18, .48)
        self.pulse_time = rng.uniform(.55, .96)
        self.shift_dir, self.kick_dir = rng.choice([-1., 1.], 2)
        self.load = rng.uniform(.22, .55)
        self.ticks = 0
        self.trace = []
        self.max_drift = self.max_shift = self.push = 0.
        self.last_gap = self.base = None
        self.shear = 0.

    def choose(self, index):
        # Both policies use the unmodified v0.4 network before carry.
        self.target = self.actor(self.observe(index))
        self.actions.append(round(self.target, 5))

    def disturb(self):
        t = self.ticks*self.m.opt.timestep
        if self.scene in ("both", "shift"):
            u = min(1., max(0., (t-self.shift_time)/.20))
            self.m.qpos_spring[self.shift_q] = self.shift_dir*.013*u*u*(3-2*u)
        self.push = self.load if self.scene in ("both", "pulse") and self.pulse_time <= t < self.pulse_time+.14 else 0.
        self.d.xfrc_applied[self.cube, :3] = (self.push*.45*self.kick_dir, 0, -self.push)
        self.ticks += 1

    def contact_shear(self):
        # Tangential load from actual finger-object contacts, in N.
        shear = 0.
        for i, c in enumerate(self.d.contact):
            a, b = c.geom
            if a not in self.parts and b not in self.parts:
                continue
            if self.contact_owner[b if a in self.parts else a] in self.ids:
                mj.mj_contactForce(self.m, self.d, i, self.wrench)
                shear += np.hypot(*self.wrench[1:3])
        return shear

    def sense(self):
        self.shear = self.contact_shear()
        gap = self.distance()
        speed = 0. if self.last_gap is None else (gap-self.last_gap)*1000
        self.last_gap = gap
        normal = max(sum(self.force), .1)
        return np.clip(np.array([(self.shear/normal-.75)*3,
                                 (self.force[0]-self.force[1])*6,
                                 self.compression/4-1, speed*3,
                                 (self.base-.62)*8]), -3, 3)

    def advance(self, q, grip):
        if self.phase == "carry":
            self.disturb()
        super().advance(q, grip)

    def segment(self, name, qs):
        if name != "carry":
            yield from super().segment(name, qs)
            return
        self.base = self.target
        self.phase = name
        try:
            for start in range(0, len(qs), PERIOD):
                x = self.sense()
                if self.feedback is not None:
                    self.target = float(np.clip(self.base+.115*np.tanh(self.feedback(x)), .39, .79))
                yield from super().segment(name, qs[start:start+PERIOD])
                drift = (self.distance()-self.gap)*1000-self.slip
                offset = self.d.qpos[self.shift_q]*1000*self.fraction
                self.max_drift = max(self.max_drift, drift)
                self.max_shift = max(self.max_shift, abs(offset))
                self.trace.append([round(float(v), 5) for v in (self.ticks*.002, self.target,
                    *self.force, self.shear, self.compression, drift, offset, self.push)])
                if self.lost or self.broken:
                    break
        finally:
            self.d.xfrc_applied[self.cube] = 0
            self.push = 0.

    def evaluate(self):
        score = super().evaluate()
        score.update(task="carry", scene=self.scene, policy="feedback" if self.feedback else "ppo",
                     peak_drift_mm=round(float(self.max_drift), 4),
                     peak_shift_mm=round(float(self.max_shift), 4),
                     pulse_s=self.pulse_time, load_N=self.load, shift_s=self.shift_time,
                     trace=self.trace)
        return score


class Start:
    """Identical pre-carry state for paired tests, including upstream failures."""
    def __init__(self, env, seed, hard):
        self.seed, self.hard = seed, hard
        env.hard = hard
        env.prepare(np.random.default_rng(seed))
        self.tail = []
        for name, qs, index in env.stages():
            if name == "carry" or self.tail:
                self.tail.append((name, qs))
            elif not env.broken and not env.lost:
                if index is not None:
                    env.choose(index)
                list(env.segment(name, qs))
        self.data = mj.MjData(env.m)
        mj.mj_copyData(self.data, env.m, env.d)
        self.values = {k: getattr(env, k) for k in (
            "cmd", "compression", "max_mm", "peak_force", "peak", "broken", "gap",
            "slip", "lost", "bilateral", "target", "actions")}
        self.force = env.force.copy()
        self.ready = not (env.broken or env.lost)

    def finish(self, env, feedback):
        env.hard = self.hard
        env.prepare(np.random.default_rng(self.seed))
        mj.mj_copyData(env.d, env.m, self.data)
        env.__dict__.update(self.values)
        env.force[:] = self.force
        env.feedback = feedback
        for name, qs in self.tail:
            if env.broken or env.lost:
                break
            list(env.segment(name, qs))
        return env.evaluate()
