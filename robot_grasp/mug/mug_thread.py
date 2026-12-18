"""SE(3) mug approaches and optional passive, collidable finger extension."""
import numpy as np
import mujoco as mj
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.mug.mug_direction import Directional
from robot_grasp.household.mug_grasp_samples import MUG
from robot_grasp.household.household_learning import run
from robot_grasp.core.lab import rotation

RADIUS = .0015


def extension(spec):
    finger = spec.body("left_finger")
    for name,start,end in [
        ("rail",[.005,.006,.039],[.0295,.006,.039]),
        ("pin",[.0295,.006,.039],[.0295,-.026,.039]),
    ]:
        finger.add_geom(name=name,type=mj.mjtGeom.mjGEOM_CAPSULE,
                        size=[RADIUS,0,0],fromto=start+end,rgba=[1,.55,.08,1])
    # The Panda uses explicit finger inertials. Include a 1 g accessory.
    finger.mass += .001
    finger.inertia[:] += [1.8e-6,2.2e-6,.6e-6]


class Blocked(Exception):
    pass


class Threading(Directional):
    def __init__(self,scale,tool=True):
        Table.__init__(self,"mug",household_scale=scale,tool=extension if tool else None)
        self.scale = scale
        self.pin = self.m.geom("pin").id if tool else None
        self.guard = self.use_boost = True

    def prepare_log(self):
        super().prepare_log()
        self.crossed = self.raised = self.loaded = 0
        self.obstruction = False
        self.first = None
        self.boost = 0.

    def preview(self,d,name,opening,gap,size):
        """Optional moving tool pose during collision checks."""

    def trajectory(self):
        # Separate MjData: a dry run never advances physics or moves the real cup.
        from robot_grasp.core.lab import quat
        from robot_grasp.clutter.clutter import PREFIXES
        d = self.ik
        m = self.m
        desk = m.geom("desk").id
        hand = self.fingers | {self.hand}
        center,yaw,size = self.obs
        for name,path,n in super().trajectory():
            if name in ("lower","approach","close"):
                samples = path if name=="lower" else np.linspace(path[0],path[-1],32)
                opening = self.preopen*.04/255
                widths = np.full(len(samples),opening)
                if name=="close":
                    widths = np.linspace(opening,.020*size+.001,len(samples))
                for q,gap in zip(samples,widths):
                    d.qpos[:] = self.d.qpos
                    d.qpos[:7] = q
                    d.qpos[self.jaw_q] = gap
                    self.preview(d,name,opening,gap,size)
                    # Inverse calibrated servo deflection for the nominal IK pose.
                    d.joint(PREFIXES[MUG]+"cube_free").qpos[:] = [
                        *(center+[.0034,-.0009]),.020*size+.005,*quat(yaw)]
                    mj.mj_fwdPosition(m,d)
                    for c in d.contact:
                        a,b = c.geom
                        if m.geom_bodyid[b] in hand:
                            a,b=b,a
                        if m.geom_bodyid[a] not in hand:
                            continue
                        if b==desk or (b in self.owners and
                                (name!="close" or a==self.pin or b not in self.parts)):
                            self.blocked = name
                            raise Blocked
            yield name,path,n

    def grip(self):
        if self.pin is not None and self.phase=="release":
            self.cmd = min(255., self.cmd+.78)
            return self.cmd
        return super().grip()

    def measure(self):
        super().measure()
        if self.phase in ("approach","lower") and self.force.max()>.01:
            self.obstruction = True
        if self.pin is None or self.phase not in ("close","lift","carry","place"):
            return
        d = self.d
        center = d.xpos[self.cube]
        rot = d.xmat[self.cube].reshape(3,3)
        mid = (d.geom_xpos[self.pin]-center)@rot
        axis = d.geom_xmat[self.pin].reshape(3,3)[:,2]@rot
        if self.phase=="close" and self.first is None:
            self.first = np.round(mid*1000,2).tolist()
        if abs(axis[1])<.1:
            return
        t = -mid[1]/axis[1]
        x,_,z = (mid+t*axis)/self.scale
        if (abs(t)+.002/abs(axis[1])>.016 or x<.0174+RADIUS/self.scale or
                ((x-.016)/.018)**2+(z/.012)**2 >= 1):
            return
        self.crossed += 1
        if center[2]>.075 and self.phase in ("lift","carry"):
            self.raised += 1
            for j,c in enumerate(d.contact):
                a,b = c.geom
                if b==self.pin:
                    a,b=b,a
                if a!=self.pin or b not in self.parts or "mug_handle_" not in self.m.geom(b).name:
                    continue
                mj.mj_contactForce(self.m,d,j,self.label_force)
                sign = 1 if c.geom[0]==self.pin else -1
                if sign*(self.label_force[:3]@c.frame.reshape(3,3))[2]>.05:
                    self.loaded += 1
                    break


def attempt(env,seed,obs,a):
    center,yaw,size = obs
    x,y,z,da,pitch,roll,force = a
    env.offset = rotation(yaw)[:2,:2] @ np.array([x,y])*.001
    env.pitch,env.roll = pitch,roll
    env.base_force = force
    env.preopen = 226 if env.pin is not None else 160
    env.close_time = 2.5 if env.pin is not None else 1.65
    env.drop_gap = .002 if env.pin is not None else .009
    env.obs = obs
    env.prepare_log()
    pose = [*(center+env.offset-getattr(env,"bias_cancel",[.0034,-.0009])),yaw+da,.04*size+.001*z,0.]

    env.blocked = None
    try:
        result = run(env,MUG,seed,env.scale,pose,"mug","risk")
    except Blocked:
        return dict(reason="blocked",stage=env.blocked,success=False,damage=False,
                    hit=False,through=False,raised=False,loaded=False,duration=0.)
    return dict(**result,hit=env.obstruction,through=env.crossed>=10,
                raised=env.raised>=10,loaded=env.loaded>=10,stage=env.last_control_stage,
                first=env.first,pairs=dict(env.lift_pairs))

# mm in mug frame, yaw delta, pitch, roll (degrees), per-finger force (N).
POSES = [
    (0,0,-17,0,10,0,.52), (0,0,-17,0,13,0,.43),
    (0,0,-17,0,10,0,.43), (0,0,-17,0,6,0,.43),
    (-1,.5,-18,1,12,2,.48), (1,-.5,-16,-1,12,-2,.46),
    (-2,0,-18,0,14,0,.5), (1,0,-15,0,9,0,.42),
    (0,0,-17,0,16,0,.48), (0,0,-17,0,4,0,.43),
    (0,0,-17,0,-10,0,.52), (0,0,-16,0,22,0,.5),
]
STOCK = (0,1,4,5,8,10)
