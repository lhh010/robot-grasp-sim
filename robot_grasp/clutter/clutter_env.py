"""Persistent multi-object Panda pick-and-place. No resets between attempts."""
import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import (MODEL, PREFIXES, SHAPES, SLOTS, axes, candidates, center, free_slots, layout,
                     observe, reset_scene, scene)
from robot_grasp.core.grasp import HOME
from robot_grasp.core.lab import TARGET
from robot_grasp.vision.rgbd import NoDetection
from robot_grasp.tactile.sensors import SensorCarry, TactileBus, network
from robot_grasp.vision.vision_env import capture


class Table(SensorCarry):
    def __init__(self,household=None, *, household_scale=1.,tool=None):
        spec = scene()
        self.items = SHAPES
        if household:
            from robot_grasp.household.household import configure
            self.items = configure(spec,household,scale=household_scale)
        if tool is not None:
            tool(spec)
        super().__init__(spec=spec)
        self.strategy = "robust"
        net = network()
        self.feedback = lambda x: net.forward(x)[0]
        with np.load(MODEL, allow_pickle=False) as f:
            self.weights = dict(f)
        m = self.m
        self.bodies = [m.body(p+"cube").id for p in PREFIXES]
        self.nominal = m.body_inertia.copy()
        self.owners = {}
        self.robot = {i for i in range(1, self.bodies[0])}
        for i,b in enumerate(self.bodies):
            for g,body in enumerate(m.geom_bodyid):
                if m.body_rootid[body] == b:
                    self.owners[g] = i

    def bind(self, i):
        prefix, m = PREFIXES[i], self.m
        self.index = i
        self.cube = self.bodies[i]
        self.cube_geom = m.geom(prefix+"cube_geom").id
        self.slider = m.body(prefix+"ballast").id
        self.shift_q = m.joint(prefix+"shift").qposadr[0]
        self.parts = {g for g,j in self.owners.items() if j==i}
        self.pad_q = slice(self.shift_q+1,self.shift_q+3)
        self.fraction = .3

    def setup(self, seed, strategy="plan", miss_once=False):
        self.sample = seed
        self.seed, self.order, self.miss_once = seed, strategy, miss_once
        self.log, self.scans, self.attempts, self.delivered = [], [], {}, {}
        self.decisions, self.joint_rng, self.joint_weights = [], None, None
        self.probe_reading, self.force_offset = None, 0.
        self.collect_touch = False
        self.schedule = None
        self.materials = []
        m = self.m
        m.qpos_spring[:] = 0
        for i in range(3):
            self.bind(i)
            rng = np.random.default_rng([seed,i,91])
            mass, mu, spring = rng.uniform([.038,1.12,180],[.118,1.5,470])
            if self.items!=SHAPES:
                from robot_grasp.household.household import PROPERTIES
                mass,mu,spring,_ = PROPERTIES[self.items[i]]
            self.materials.append((mass,mu,spring))
            m.body_mass[self.cube] = .7*mass-.01
            m.body_inertia[self.cube] = self.nominal[self.cube]*((.7*mass-.01)/.025)
            m.body_mass[self.slider] = .3*mass
            m.body_inertia[self.slider] = .4*.3*mass*.004**2
            m.geom_friction[list(self.parts),0] = mu
            m.geom_rgba[self.cube_geom] = ([.95,.69,.28,1] if self.items==SHAPES
                                            else PROPERTIES[self.items[i]][3])
            for side in (-1,1):
                b = m.body(f"{PREFIXES[i]}face{side}").id
                m.jnt_stiffness[m.body_jntadr[b]] = spring
                m.dof_damping[m.body_dofadr[b]] = 1.7*np.sqrt(.005*spring)
        mj.mj_setConst(m,self.d)
        if self.items==SHAPES:
            reset_scene(self,layout(np.random.default_rng(seed)))
        else:
            from robot_grasp.household.household import place
            place(self,seed)
        mj.mj_step(m,self.d,nstep=100)
        self.phase, self.score = "ready", None
        self.target_name = None
        self.prepare_control(0)

    def prepare_control(self, trial):
        self.touch_cap = None
        self.cmd, self.target = 255., TARGET
        self.force = np.zeros(2)
        self.peak_force = self.peak = self.tilt = self.compression = self.max_mm = 0.
        self.bilateral = self.released = self.broken = self.lost = False
        self.slip = self.last_gap = self.base = self.previous_mm = None
        self.gap = self.ticks = 0
        self.history, self.actions, self.trace, self.packets = [], [], [], []
        self.max_drift = self.max_shift = self.push = self.shear = 0.
        self.contacts_other = set()
        self.score = None
        rng = np.random.default_rng([self.seed,self.index,trial,17])
        self.shift_time = rng.uniform(.18,.48)
        self.pulse_time = rng.uniform(.55,.96)
        self.shift_dir,self.kick_dir = rng.choice([-1.,1.],2)
        self.load = rng.uniform(.22,.55)
        self.settings = (int(rng.integers(2**32)),1.,2,True)
        self.bus = TactileBus(*self.settings)
        self.mass,self.mu,self.spring = self.materials[self.index]
        self.d.xfrc_applied[:] = 0.

    def advance(self, q, grip):
        super().advance(q, grip)
        for c in self.d.contact:
            a,b = c.geom
            for g,h in ((a,b),(b,a)):
                j = self.owners.get(g)
                if j is not None and j != self.index and (h in self.parts or
                        self.m.geom_bodyid[h] in self.robot):
                    self.contacts_other.add(j)

    def grip(self):
        if self.miss_once and not self.log and self.phase == "close":
            return 255.
        if self.touch_cap is not None:
            self.target = min(self.target,self.touch_cap)
        return super().grip()

    @property
    def damage_limit(self):
        from robot_grasp.core.lab import LIMIT
        return .78 if self.items[self.index]=="egg" else LIMIT

    def measure(self):
        super().measure()
        if self.items[self.index]=="egg" and self.peak_force>self.damage_limit:
            self.broken = True
            self.m.geom_rgba[self.cube_geom] = [.9,.03,.05,1]

    def trajectory(self):
        return super().trajectory(self.pick_height, 1.75)

    def move_open(self, dest, count):
        start = self.d.ctrl[:7].copy()
        for i in range(1,count+1):
            t = i/count
            self.advance(start+(dest-start)*t*t*(3-2*t),255.)
            if i%10==0:
                yield

    def withdraw(self, failed):
        self.phase = "withdraw"
        if failed:
            # Open before lifting clear, using the measured wrist pose.
            yield from self.move_open(self.d.ctrl[:7].copy(), 200)
            hand = self.d.xmat[self.hand].reshape(3,3)
            point = self.d.xpos[self.hand]+hand@self.tcp
            if point[2]<.145:
                point[2] = .17
                mj.mju_mat2Quat(self.target_quat,hand.ravel())
                yield from self.move_open(self.solve(point,self.d.qpos[:7]), 500)
        yield from self.move_open(HOME, 700)
        yield from self.move_open(HOME, 150)

    def run_pick(self, poses, choice, slot, *, body_index=None):
        self.probe_reading = None
        if self.order in ("risk","active","adaptive"):
            self.force_offset = 0.
        p = poses[choice["index"]]
        name = self.target_name = p.shape
        self.start = center(p)+choice["offset"]*axes(p.yaw)[0]
        self.yaw, self.pick_height = p.yaw, .5*p.top+.004
        self.goal = SLOTS[slot].copy()
        # Simulator-only sensor/metric binding, after the plan is selected.
        self.bind(self.items.index(name) if body_index is None else body_index)
        trial = self.attempts.get(name,0)
        self.prepare_control(trial)
        self.attempts[name] = trial+1
        self.m.qpos_spring[self.shift_q] = 0.
        start_time = self.d.time
        before = self.d.xpos[self.bodies].copy()
        reason = None
        try:
            stages = list(self.stages())
        except RuntimeError as exc:
            if "IK did not converge" not in str(exc):
                raise
            reason, stages = "IK", []
        for phase, qs, index in stages:
            if phase=="close" and self.order=="adaptive":
                from robot_grasp.exploration.exploration import probe
                lift = next(path for name,path,_ in stages if name=="probe")
                reason = yield from probe(self,qs,lift,self.scans[-1],p,choice)
                if reason:
                    break
            elif phase=="close" and (self.collect_touch or self.order=="active"):
                from robot_grasp.exploration.active_touch import explore
                lift = next(path for name,path,_ in stages if name=="probe")
                reason = yield from explore(self,qs,lift,self.scans[-1])
                if reason:
                    break
                if self.order=="active":
                    from robot_grasp.exploration.touch_policy import infer
                    scan = self.scans[-1]
                    estimate = infer(scan["touch"],p.shape,scan["forecast"]["damage"])
                    scan["before_close"] = estimate
                    self.touch_cap = estimate["cap"]
                    self.target = min(TARGET,self.touch_cap)
            if index is not None:
                if index == 0:
                    self.probe_reading = [float(self.slip), self.compression, *self.force.tolist()]
                    if self.order in ("risk","active","adaptive"):
                        from robot_grasp.exploration.risk_policy import refine
                        self.force_offset = refine(p,choice,self.probe_reading,self.scans[-1])
                self.choose(index)
                if self.force_offset:
                    self.target = float(np.clip(self.target+self.force_offset,.39,.79))
                if self.touch_cap is not None:
                    self.target = min(self.target,self.touch_cap)
                if self.force_offset or self.touch_cap is not None:
                    self.actions[-1] = round(self.target,5)
            yield from self.segment(phase,qs)
            if self.broken or self.lost or self.contacts_other:
                reason = "damage" if self.broken else "slip" if self.lost else "contact"
                break
            if phase=="close" and self.force.max()<.02:
                reason = "empty"
                break
        if not reason and not self.evaluate()["success"]:
            reason = "placement"
        yield from self.withdraw(bool(reason))
        if self.contacts_other:
            reason = "contact"
        if self.broken or not reason:
            self.attempts[name] = 2
        if not reason:
            self.delivered[name] = slot
        shifts = np.linalg.norm(self.d.xpos[self.bodies,:2]-before[:,:2],axis=1)
        self.log.append(dict(target=name, slot=slot, choice=choice, reason=reason or "pass",
            contacts=[self.items[j] for j in sorted(self.contacts_other)],
            other_motion_mm=round(float(max(np.delete(shifts,self.index)))*1000,3),
            peak_N=round(self.peak_force,4), duration=round(self.d.time-start_time,3),
            material=[round(float(x),5) for x in self.materials[self.index]],
            feedback_steps=len(self.trace),probe=self.probe_reading,force_offset=self.force_offset))

    def run_table(self, renderer, on_scan=None):
        from robot_grasp.clutter.push_grasp import MAX_PUSHES, plan_push, execute
        budget = 6 + (MAX_PUSHES if self.order in ("push","joint","risk","active","adaptive") else 0)
        for step in range(budget+1):
            self.phase = "observe"
            frame = capture(renderer,self,self.seed+step*100003)
            issue = None
            try:
                if self.items==SHAPES:
                    poses = observe(*frame,self.weights)
                else:
                    from robot_grasp.household.household import detect
                    poses = detect(frame[1],self.items)
                if len({p.shape for p in poses})!=len(poses):
                    raise NoDetection("ambiguous instances")
            except NoDetection as exc:
                poses, issue = [], str(exc)
            choices = candidates(poses,self.attempts,self.order)
            renderer.update_scene(self.d, camera="bins")
            free = [j for j in free_slots(renderer.render()) if j not in self.delivered.values()]
            scan = dict(time=round(self.d.time,3), objects=[p.record() for p in poses],
                        candidates=choices, issue=issue, free_slots=free)
            self.scans.append(scan)
            if self.order=="push" and self.items==SHAPES and not choices and not issue and free and step<budget:
                pushes = [s for s in self.log if s.get("kind")=="push"]
                scan["push"] = plan_push(poses,self.attempts,pushes)
            if self.order in ("joint","risk","active","adaptive") and not issue and free and step<budget and len(self.delivered)<3:
                pushes = [s for s in self.log if s.get("kind")=="push"]
                if self.order in ("risk","active","adaptive"):
                    from robot_grasp.exploration import risk_policy
                    action,decision = risk_policy.select(poses,self.attempts,pushes,scan)
                else:
                    from robot_grasp.clutter.joint_policy import load, select
                    weights = load() if self.joint_weights is None else self.joint_weights
                    action,decision = select(poses,self.attempts,pushes,weights,self.joint_rng)
                if action is not None:
                    self.decisions.append(decision)
                    scan["probability"] = decision[2]
                    scan["action_count"] = len(decision[0])
                    if "mm" in action:
                        scan["push"] = action
                    else:
                        choices.remove(action)
                        choices.insert(0,action)
            if on_scan:
                on_scan(frame,scan)
            yield
            if len(self.delivered)==3 or step==budget:
                break
            if scan.get("push"):
                yield from execute(self, poses, scan["push"])
                continue
            if not choices:
                break
            if not free:
                scan["issue"]="no free destination"
                break
            yield from self.run_pick(poses,choices[0],free[0])
        self.phase="done"
        settled = []
        for name,slot in self.delivered.items():
            b = self.bodies[self.items.index(name)]
            pos = self.d.xpos[b]
            velocity = self.d.qvel[self.m.body_dofadr[b]:][:3]
            if (np.linalg.norm(pos[:2]-SLOTS[slot])<.035 and abs(pos[2]-.02)<.005
                    and np.linalg.norm(velocity)<.03):
                settled.append(name)
        self.score = dict(success=len(settled)==3, count=len(settled), settled=settled,
                          seed=self.seed, order=self.order, fault=self.miss_once,
                          log=self.log, scans=self.scans)
