"""Compliant telescoping mug probe. SI units except where marked."""
import mujoco as mj
import numpy as np
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.mug.mug_thread import Threading, attempt, RADIUS

# Spring-rest depth (mm), tip lift (mm), release clearance (mm), delay (ms).
LEVELS = ((10.,13.,16.), (6.,10.,14.), (5.,8.,11.), (0.,120.,240.))


def flex_tip(spec):
    finger = spec.body("left_finger")
    cap = mj.mjtGeom.mjGEOM_CAPSULE
    finger.add_geom(name="rail",type=cap,size=[RADIUS,0,0],
                    fromto=[.005,.006,.039,.028,.006,.039],rgba=[.9,.5,.1,1])
    finger.mass += .0004
    tip = finger.add_body(name="flex",pos=[.028,.003,.039])
    for name,axis,bounds,k,b in (
        ("extend",[0,-1,0],[-.002,.018],130.,.75),
        ("support",[0,0,-1],[-.006,.016],26.,.35),
        ("float",[1,0,0],[-.007,.007],32.,.38)):
        tip.add_joint(name=name,type=mj.mjtJoint.mjJNT_SLIDE,axis=axis,limited=True,
                      range=bounds,stiffness=[k],damping=[b],armature=.001)
    tip.add_geom(name="pin",type=cap,size=[RADIUS,0,0],mass=.0006,
                 fromto=[0,.016,0,0,-.016,0],rgba=[.1,.8,.8,1])


class Flexible(Threading):
    def __init__(self,scale,late=False):
        self.late = late
        Table.__init__(self,"mug",household_scale=scale,tool=flex_tip)
        self.scale = scale
        self.pin = self.m.geom("pin").id
        self.fingers.add(self.m.body("flex").id)
        self.contact_owner[self.pin] = self.ids[0]
        self.slide = [int(self.m.joint(n).qposadr[0]) for n in ("extend","support","float")]
        self.bias_cancel = np.zeros(2)
        self.guard = self.use_boost = True

    def decide(self,k):
        size = self.obs[2]
        x = [float((size-1)*10),float(self.obs[1]/40),float((self.obs[0][0]-.49)*20),
             float((self.obs[0][1]+.15)*30)]
        if k:
            x += [*np.clip((self.force-.5)*4,-2,2).tolist(),min(self.compression/3,2.),
                  min(self.pin_force*5,2.),float(self.d.qpos[self.slide[1]]*100)]
        else:
            x += [0.]*5
        action = self.policy_fn(k,x)
        self.choices.append(action)
        return LEVELS[k][action]

    def prepare_log(self):
        super().prepare_log()
        self.choices = []
        self.radial = .026*self.obs[2]-.028
        self.preopen = 175
        self.close_time = 1.95
        self.depth = self.decide(0)
        self.support = self.pin_force = self.pin_peak = 0.
        self.steps = 0
        self.release_delay = self.clearance = None
        self.max_extension = 0.

        self.release_peak = 0.
        self.retracted = False
        self.seen = []
        self.q_drop = None

    def preview(self,d,name,opening,gap,size):
        d.qpos[self.slide[2]] = self.radial
        if name=="close":
            d.qpos[self.slide[0]] = self.depth*.001*(opening-gap)/(opening-.020*size-.001)

    def segment(self,name,qs):
        if name!=self.phase:
            self.steps = 0
            self.seen.append(name)
        if name=="adjust":
            self.support = self.decide(1)
        elif name=="place":
            self.clearance = self.decide(2)
            # Shorten the descent according to the measured grasp and selected clearance.
            lo,hi = 0,len(qs)-1
            while lo<hi:
                j = (lo+hi)//2
                self.ik.qpos[:7] = qs[j]
                mj.mj_kinematics(self.m,self.ik)
                h = (self.ik.xpos[self.hand]+self.ik.xmat[self.hand].reshape(3,3)@self.tcp)[2]
                if h>self.pick_height+self.clearance*.001:
                    lo = j+1
                else:
                    hi = j
            self.q_drop = qs[lo].copy()
            qs[lo:] = self.q_drop
        elif name=="release":
            self.release_delay = self.decide(3)
            self.retracted = bool(self.d.qpos[self.slide[0]]<.001 and self.pin_force<.02)
            qs = np.repeat(self.q_drop[None,:],len(qs)+int(self.release_delay/2),axis=0)
        elif name=="retreat" and self.q_drop is not None:
            qs += np.linspace(1,0,len(qs))[:,None]*(self.q_drop-qs[0])
            self.q_drop = None
        yield from super().segment(name,qs)

    def grip(self):
        self.steps += 1
        phase = self.phase
        if phase=="release" and self.steps>self.release_delay/2:
            self.cmd = min(255.,self.cmd+1.1)
            return self.cmd
        if phase=="release":
            self.cmd = np.clip(self.cmd-.002*np.clip(420*(.42-self.force.max()),-140,74),0,255)
            return self.cmd
        return super().grip()

    def advance(self,q,grip):
        if hasattr(self,"steps"):
            self.m.qpos_spring[self.slide[2]] = self.radial
            ext,lift = 0.,0.
            if self.phase=="close":
                ext = self.depth*min(1.,self.steps/320)
            elif self.phase in ("probe","adjust","lift","carry"):
                ext,lift = self.depth,self.support
            elif self.phase=="place" and self.late:
                ext,lift = self.depth,self.support
            elif self.phase=="place":
                # Unload vertically before drawing the pin back through the ear.
                ext = self.depth*np.clip((300-self.steps)/160,0,1)
                lift = self.support*max(0.,1-self.steps/120)
            if self.pin_force>.18:
                lift = min(lift,self.d.qpos[self.slide[1]]*1000+3.)
            for idx,mm in zip(self.slide,(ext,lift)):
                target = self.m.qpos_spring[idx]
                self.m.qpos_spring[idx] += max(-.00016,min(.00016,.001*mm-target))
        super().advance(q,grip)

    def measure(self):
        super().measure()
        self.pin_force = 0.
        for j,c in enumerate(self.d.contact):
            if self.pin in c.geom and any(i in self.parts for i in c.geom):
                mj.mj_contactForce(self.m,self.d,j,self.label_force)
                self.pin_force += float(self.label_force[0])
        self.pin_peak = max(self.pin_peak,self.pin_force)
        self.max_extension = max(self.max_extension,float(self.d.qpos[self.slide[0]]))
        if self.phase=="release":
            self.release_peak = max(self.release_peak,float(max(self.force)))


def episode(env,seed,obs,policy):
    env.policy_fn = policy
    row = attempt(env,seed,obs,(0,0,-17,0,10,0,.52))
    return dict(seed=seed,scale=env.scale,actions=env.choices,seen=env.seen,
                loaded_ms=env.loaded*2,retracted=env.retracted,pin_peak=round(env.pin_peak,4),
                stroke_mm=round(env.max_extension*1000,2),
                release_peak=round(env.release_peak,4),**row)


class PressureRelief(Flexible):
    """Extra jaw-opening command during descent and release, with a bounded rate."""
    def grip(self):
        command = super().grip()
        if self.phase in ("place","release") and max(self.force)>.575:
            self.cmd = min(255.,command+min(3.,30*(max(self.force)-.575)))
            return self.cmd
        return command
