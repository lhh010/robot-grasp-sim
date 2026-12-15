"""Panda grasping with two independently compressible spring-damper faces."""
from pathlib import Path

import mujoco as mj
import numpy as np

from lab import Lab, SCENE, LIMIT, TARGET, load_policy

ROOT = Path(__file__).resolve().parent
MAX_MM = 8.
POLICIES = ("fixed", "high", "tree", "ppo")


def elastic_spec(ballast=False):
    spec = mj.MjSpec.from_file(str(SCENE))
    core = spec.geom("cube_geom")
    core.size[1] = .011
    add_faces(spec.body("cube"), "", ballast)
    return spec


def add_faces(body, prefix, ballast=True):
    if ballast:
        slider = body.add_body(name=prefix+"ballast")
        slider.add_joint(name=prefix+"shift", type=mj.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0],
                         stiffness=[180], damping=[4.], range=[-.015, .015], limited=True)
        slider.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[.004, 0, 0],
                        mass=.01, contype=0, conaffinity=0)
        slider.add_site(type=mj.mjtGeom.mjGEOM_SPHERE, size=[.0025, 0, 0],
                        pos=[0, 0, .0205], rgba=[1, .18, .08, 1])
    for side in (-1, 1):
        face = body.add_body(name=f"{prefix}face{side}", pos=[0, side*.0155, 0])
        face.add_joint(type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, -side, 0],
                       stiffness=[220], damping=[2.], range=[0, .006], limited=True)
        face.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[.02, .0045, .019],
                      rgba=[.17, .74, .82, 1], mass=.005, friction=[1.3, .01, .001],
                      condim=4)


class Elastic(Lab):
    def __init__(self, hard=False, ballast=False, spec=None):
        super().__init__("adaptive", hard, elastic_spec(ballast) if spec is None else spec)
        self.faces = [self.m.body(f"face{s}").geomadr[0] for s in (-1, 1)]
        self.parts = {self.cube_geom, *self.faces}
        self.pad_q = slice(-2, None)
        self.tree = load_policy()
        self.actor = None
        self.strategy = "fixed"

    def prepare(self, rng, target=TARGET, policy=None):
        super().prepare(rng)
        m = self.m
        self.mass = float(m.body_mass[self.cube])
        self.mu = float(m.geom_friction[self.cube_geom, 0])
        self.spring = rng.uniform(150, 480)
        m.body_mass[self.cube] -= .01
        m.body_inertia[self.cube] = self.inertia * ((self.mass-.01)/.025)
        m.geom_friction[self.faces, 0] = self.mu
        m.jnt_stiffness[-2:] = self.spring
        m.dof_damping[-2:] = 1.7*np.sqrt(.005*self.spring)
        mj.mj_setConst(m, self.d)
        self.reset(self.start)
        self.compression = self.max_mm = 0.
        self.actions = []
        self.lost = False
        self.gap = 0.
        self.m.geom_rgba[self.cube_geom] = [.95, .69, .28, 1]

    def measure(self):
        self.force.fill(0)
        for i, c in enumerate(self.d.contact):
            a, b = c.geom
            if a not in self.parts and b not in self.parts:
                continue
            body = self.contact_owner[b if a in self.parts else a]
            if body in self.ids:
                mj.mj_contactForce(self.m, self.d, i, self.wrench)
                self.force[self.ids.index(body)] += self.wrench[0]
        self.compression = max(0., float(sum(self.d.qpos[self.pad_q])*1000))
        self.max_mm = max(self.max_mm, self.compression)
        self.peak_force = max(self.peak_force, float(self.force.max()))
        self.broken = self.peak_force > LIMIT or self.max_mm > MAX_MM
        if self.broken:
            self.m.geom_rgba[self.cube_geom] = [.9, .03, .05, 1]
        z = float(self.d.xpos[self.cube, 2])
        self.peak = max(self.peak, z)
        if z > .075 and self.phase in ("lift", "carry") and min(self.force) > .01:
            self.bilateral = True

    def distance(self):
        return float(self.d.xpos[self.hand, 2] - self.d.xpos[self.cube, 2])

    def observe(self, index):
        drift = (self.distance()-self.gap)*1000
        return np.array([self.slip/1.5-1, self.compression/4-1,
                         (max(self.force)-.55)*4, np.clip((drift-self.slip)/2, -2, 2),
                         index-1.])

    def choose(self, index):
        if self.strategy == "ppo":
            self.target = self.actor(self.observe(index))
        elif self.strategy == "tree":
            p = self.tree
            self.target = p["high"] if self.slip > p["split_mm"] else p["low"]
        else:
            self.target = .73 if self.strategy == "high" else TARGET
        self.actions.append(round(self.target, 5))

    def stages(self):
        for name, path, n in self.trajectory():
            u = np.arange(1, n+1)/n
            s = u*u*(3-2*u)*(len(path)-1)
            k = np.minimum(s.astype(int), len(path)-2)
            q = path[k] + (s-k)[:, None]*(path[k+1]-path[k])
            if name == "lift":
                yield name, q[:150], 1
                yield name, q[150:300], 2
                yield name, q[300:], None
            else:
                yield name, q, 0 if name == "adjust" else None

    def segment(self, name, qs):
        self.phase = name
        for i, q in enumerate(qs, 1):
            self.advance(q, self.grip())
            self.measure()
            if name in ("lift", "carry") and self.distance()-self.gap > .012:
                self.lost = True
            if self.broken or self.lost:
                self.history.append((self.d.time, *self.force))
                return
            if i % 10 == 0:
                self.history.append((self.d.time, *self.force))
                yield
        if name == "close":
            self.gap = self.distance()
        elif name == "probe":
            self.slip = (self.distance()-self.gap)*1000
        elif name == "release":
            self.released = bool(max(self.force) == 0 and min(self.d.qpos[self.jaw_q]) > .03)

    def run(self):
        for name, qs, index in self.stages():
            if index is not None:
                self.choose(index)
            yield from self.segment(name, qs)
            if self.broken or self.lost:
                break
        self.phase = "done"
        self.score = self.evaluate()

    def evaluate(self):
        score = super().evaluate()
        score.update(task="elastic", policy=self.strategy, mass_g=round(self.mass*1000, 2),
                     friction=round(self.mu, 4), stiffness=round(self.spring, 2),
                     max_mm=round(self.max_mm, 4), residual_mm=round(self.compression, 4),
                     actions=self.actions, lost=self.lost, end_s=round(self.d.time, 3))
        score["success"] &= not self.lost and self.compression < .3
        return score


class Probe:
    """Snapshot after the common 4 mm test lift, before any policy action."""
    def __init__(self, lab, seed, hard):
        self.seed, self.hard = seed, hard
        lab.hard = hard
        lab.prepare(np.random.default_rng(seed))
        self.tail = []
        for name, qs, index in lab.stages():
            if index is not None or self.tail:
                self.tail.append((name, qs, index))
            elif not lab.broken:
                list(lab.segment(name, qs))
        self.state = mj.MjData(lab.m)
        mj.mj_copyData(self.state, lab.m, lab.d)
        self.values = {k: getattr(lab, k) for k in (
            "cmd", "compression", "max_mm", "peak_force", "peak", "broken", "gap", "slip")}
        self.force = lab.force.copy()

    def restore(self, lab):
        lab.hard = self.hard
        lab.prepare(np.random.default_rng(self.seed))
        mj.mj_copyData(lab.d, lab.m, self.state)
        lab.__dict__.update(self.values)
        lab.force[:] = self.force

    def finish(self, lab, policy):
        self.restore(lab)
        lab.strategy = policy
        for name, qs, index in self.tail:
            if lab.broken or lab.lost:
                break
            if index is not None:
                lab.choose(index)
            list(lab.segment(name, qs))
        return lab.evaluate()
