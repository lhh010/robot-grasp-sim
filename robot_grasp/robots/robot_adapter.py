"""Robot descriptions and task-independent Cartesian controls for the shared bench."""
from robot_grasp.paths import PROJECT
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from robot_grasp.core.grasp import DOWN, HOME
from robot_grasp.core.lab import rotation

MODEL = PROJECT/"model"
G = mj.mjtGeom


@dataclass(frozen=True)
class Arm:
    label: str
    path: str
    home: tuple
    hand: str
    tcp: float
    fingers: tuple
    signs: tuple
    # Number of driven jaw axes and force ratio for the built-in transmission.
    transmission: tuple
    mount: object = None
    yaw_offset: float = 0.
    riser: float = 0.
    ik_seed: tuple = ()
    base_x: float = 0.
    forward_x: bool = False


def parallel_tool(spec):
    """Project-local 80 mm parallel tool on the UR flange, not a vendor gripper."""
    wrist = spec.body("wrist_3_link") or spec.body("gripper")
    site = spec.site("attachment_site")
    hand = wrist.add_body(name="parallel80",pos=site.pos,quat=site.quat)
    hand.add_geom(type=G.mjGEOM_BOX,pos=[0,0,.021],size=[.026,.054,.021],
                  rgba=[.13,.17,.22,1],mass=.22)
    hand.add_geom(type=G.mjGEOM_BOX,pos=[0,0,.022],size=[.0265,.0545,.005],
                  rgba=[.18,.63,.89,1],mass=0,contype=0,conaffinity=0)
    for side,name in ((1,"jaw_l"),(-1,"jaw_r")):
        jaw = hand.add_body(name=name,pos=[0,0,.042])
        jaw.add_joint(name=name,type=mj.mjtJoint.mjJNT_SLIDE,axis=[0,side,0],
                      limited=True,range=[0,.04])
        jaw.add_geom(type=G.mjGEOM_BOX,pos=[0,side*.009,.018],size=[.009,.005,.018],
                     mass=.025,rgba=[.66,.71,.76,1])
        jaw.add_geom(type=G.mjGEOM_BOX,pos=[0,side*.005,.045],size=[.009,.005,.011],
                     mass=.012,rgba=[.18,.21,.26,1])
        spec.add_actuator(name=name,trntype=mj.mjtTrn.mjTRN_JOINT,target=name,
                          forcelimited=True,forcerange=[-8,8])


def so_tool(spec):
    # Keep the five arm joints. Exchange the asymmetric claw at the roll flange.
    spec.delete(spec.actuator("gripper"))
    hand = spec.body("gripper")
    for obj in [*hand.bodies,*hand.geoms,*hand.sites]:
        spec.delete(obj)
    hand.add_site(name="attachment_site",pos=[0,0,-.01],quat=[0,1,0,0],size=[.001]*3)
    parallel_tool(spec)


def widow_pads(spec):
    # Simplified flat contact surfaces on the coupled sliders.
    for side,name in [(1,"left"),(-1,"right")]:
        finger = spec.body(f"wx250s/{name}_finger_link")
        for geom in list(finger.geoms):
            if geom.contype:
                spec.delete(geom)
        finger.add_geom(type=G.mjGEOM_BOX,size=[.012,.005,.012],pos=[.045,side*.005,0],
                        rgba=[.19,.22,.25,1],mass=0)


ARMS = {
    "panda":Arm("Panda","panda",tuple(HOME),"hand",.103,
                ("left_finger","right_finger"),(1,1),(2.,),ik_seed=(-.32,.05,0.,-2.58,0.,2.63,.45)),
    "piper":Arm("PiPER","agilex_piper/piper",(0,1.57,-1.3485,0,.8,0),
                "link6",.123,("link7","link8"),(1,-1),(2.,),yaw_offset=180.,riser=.15),
    "ur5e":Arm("UR5e","universal_robots_ur5e/ur5e",(-3.14,-1.57,1.57,-1.57,-1.57,-1.57),
               "parallel80",.087,("jaw_l","jaw_r"),(1,1),(1.,1.),parallel_tool),
    "wx250s":Arm("WidowX 250S","trossen_wx250s/wx250s",(0,-.96,1.16,0,-.3,0),
                 "wx250s/gripper_link",.111,("wx250s/left_finger_link","wx250s/right_finger_link"),
                 (1,-1),(2.,),widow_pads,ik_seed=(0,.4,.1,0,1.07,0),forward_x=True),
    "so101":Arm("SO-101","robotstudio_so101/so101",(0,0,0,0,0),
                "parallel80",.087,("jaw_l","jaw_r"),(1,1),(1.,1.),so_tool,
                riser=.08,base_x=.204,ik_seed=(.6,.3,.2,1.,-.6)),
}


def robot_spec(arm):
    s = mj.MjSpec.from_file(str(MODEL/(arm.path+".xml")))
    for key in list(s.keys):
        s.delete(key)
    if arm.mount:
        arm.mount(s)
    s.worldbody.bodies[0].pos[0] += arm.base_x
    if arm.riser:
        s.worldbody.bodies[0].pos[2] += arm.riser
        s.worldbody.add_geom(type=G.mjGEOM_CYLINDER,size=[.081,arm.riser/2,0],
                             pos=[arm.base_x,0,arm.riser/2],rgba=[.17,.21,.28,1])
    for body in s.bodies:
        if body.name!="world":
            body.gravcomp = 1.
    return s


class Robot:
    def __init__(self,arm,m):
        self.arm,self.m = arm,m
        self.d,self.ik = mj.MjData(m),mj.MjData(m)
        self.n = n = len(arm.home)
        self.hand = m.body(arm.hand).id
        self.fingers = [m.body(name).id for name in arm.fingers]
        joints = m.body_jntadr[self.fingers]
        self.jaws = m.jnt_qposadr[joints]
        self.tcp = np.array([0.,0.,arm.tcp])
        self.frame = rotation(arm.yaw_offset)@DOWN
        if arm.forward_x:
            self.tcp = np.array([arm.tcp,0.,0.])
            self.frame = rotation(0,90)
            m.dof_armature[joints] = .01
            m.dof_frictionloss[joints] = 0.
        self.jp,self.jr = np.empty((2,3,m.nv))
        self.lo,self.hi = m.jnt_range[:n].T
        assert np.array_equal(m.actuator_trnid[:n,0],np.arange(n))
        assert m.nu==n+len(arm.transmission)
        # Matched position servo with gravity compensation and velocity feedforward.
        kp = np.array([2200.,2200.,1800.]+[550.]*(n-3))
        kv = np.array([140.,140.,110.]+[30.]*(n-3))
        m.actuator_gainprm[:n,0] = kp
        m.actuator_biasprm[:n,1] = -kp
        m.actuator_biasprm[:n,2] = -kv
        self.lead = kv/kp
        # Convert position setpoints to bounded force commands via existing transmissions.
        m.actuator_ctrllimited[n:] = 0
        m.actuator_gainprm[n:,0] = arm.transmission
        m.actuator_biasprm[n:,:] = 0
        m.dof_damping[m.jnt_dofadr[joints]] = 14.

    def solve(self,xyz,yaw,start):
        m,d = self.m,self.ik
        target = np.empty(4)
        mj.mju_mat2Quat(target,(rotation(yaw)@self.frame).ravel())
        q = np.array(start,float)
        for _ in range(160):
            d.qpos[:self.n] = q
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            pos = d.xpos[self.hand]+d.xmat[self.hand].reshape(3,3)@self.tcp
            e = xyz-pos
            rot = np.empty(3)
            mj.mju_subQuat(rot,target,d.xquat[self.hand])
            rot = d.xmat[self.hand].reshape(3,3)@rot
            if np.linalg.norm(e)<.00008 and np.linalg.norm(rot)<.001:
                return q
            mj.mj_jac(m,d,self.jp,self.jr,pos,self.hand)
            j = np.vstack((self.jp[:,:self.n],.25*self.jr[:,:self.n]))
            dq = j.T@np.linalg.solve(j@j.T+.0003*np.eye(6),np.r_[e,.25*rot])
            q = np.clip(q+np.clip(dq,-.17,.17),self.lo+.003,self.hi-.003)
        raise ValueError(f"IK at {xyz}: {np.linalg.norm(e):.3f} m, {q.round(3)}")

    def opening(self):
        return float(self.d.qpos[self.jaws]@self.arm.signs)

    def step(self,q,qd,effort):
        self.d.ctrl[:self.n] = q+self.lead*qd
        self.d.ctrl[self.n:] = np.clip(effort,-1.2,2.)
        mj.mj_step(self.m,self.d)
