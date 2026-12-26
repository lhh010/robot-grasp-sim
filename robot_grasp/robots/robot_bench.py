"""Shared single-object pick-and-place, independent of robot joint count."""
import numpy as np
import mujoco as mj

from robot_grasp.core.elastic import add_faces, MAX_MM
from robot_grasp.household.household import PROPERTIES, configure
from robot_grasp.core.lab import LIMIT, quat, rotation
from robot_grasp.robots.robot_adapter import ARMS, G, Robot, robot_spec

ITEMS = ("cube","ball","bottle","egg","mug")
GOAL = np.array([.39,.13])
DT = .002


def scene(arm,item):
    spec = robot_spec(arm)
    spec.option.timestep = DT
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 5
    w = spec.worldbody
    spec.add_texture(type=mj.mjtTexture.mjTEXTURE_SKYBOX,builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[.14,.23,.34],rgb2=[.04,.075,.12],width=256,height=1536)
    spec.visual.headlight.ambient[:] = [.3,.3,.34]
    spec.visual.headlight.diffuse[:] = [.31,.31,.31]
    w.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,pos=[.8,-.5,1.4],dir=[-.45,.4,-1],
                diffuse=[.55,.52,.49],specular=[.13,.13,.13],castshadow=True)
    w.add_light(type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,pos=[.1,1,1],dir=[.25,-1,-.6],
                diffuse=[.23,.30,.42],specular=[.08,.08,.09],castshadow=False)
    w.add_geom(name="desk",type=G.mjGEOM_BOX,pos=[.37,0,-.035],size=[.49,.43,.035],
               rgba=[.22,.28,.36,1],friction=[.85,.005,.0001])
    w.add_site(name="goal",type=G.mjGEOM_BOX,pos=[*GOAL,.0006],size=[.057,.057,.0005],
               rgba=[.18,.85,.48,.9])
    body = w.add_body(name="cube",pos=[.39,-.12,.022])
    body.add_freejoint(name="cube_free")
    geom = body.add_geom(name="cube_geom",type=G.mjGEOM_BOX,size=[.02]*3,
                         rgba=[.98,.48,.12,1],mass=.05,friction=[1.6,.01,.001],condim=4)
    if item!="cube":
        add_faces(body,"",True)
        configure(spec,None,single=item)
        mass,mu,k,_ = PROPERTIES[item]
        geom.mass = .7*mass-.01-(.02 if item=="mug" else 0.)
        spec.body("ballast").geoms[0].mass = .3*mass
        for side in (-1,1):
            j = spec.body(f"face{side}").joints[0]
            j.stiffness[0] = k
            j.damping[0] = 1.7*np.sqrt(.005*k)
        for b in (body,*body.bodies):
            for g in b.geoms:
                g.friction[0] = mu
    return spec.compile()


def fixture(seed):
    rng = np.random.default_rng(seed)
    return np.array([.39,-.12])+rng.uniform(-.022,.022,2),float(rng.uniform(-30,30))


class Trial:
    def __init__(self,robot,item):
        self.robot,self.item = robot,item
        self.m = m = scene(ARMS[robot],item)
        self.config = ARMS[robot]
        self.arm = Robot(self.config,m)
        self.d = self.arm.d
        self.body = m.body("cube").id
        self.pads = [int(m.body(f"face{i}").jntadr[0]) for i in (-1,1)] if item!="cube" else []
        self.pad_q = m.jnt_qposadr[self.pads]
        self.parts = set(np.where(m.body_rootid[m.geom_bodyid]==self.body)[0])
        self.force = np.zeros(2)
        self.wrench = np.empty(6)
        self.limit = .78 if item=="egg" else LIMIT

    def reset(self,seed,noisy=False):
        self.seed = seed
        self.start,self.yaw = fixture(seed)
        self.noisy = noisy
        self.offset = np.zeros(3)
        if noisy:
            rng = np.random.default_rng([seed,19])
            self.offset = rng.uniform(-1,1,3)*[.005,.005,10.]
        arm,d = self.arm,self.d
        mj.mj_resetData(self.m,d)
        d.qpos[:arm.n] = d.ctrl[:arm.n] = self.config.home
        d.qpos[arm.jaws] = np.array(self.config.signs)*.032
        d.joint("cube_free").qpos[:] = [*self.start,.022,*quat(self.yaw)]
        mj.mj_forward(self.m,d)
        self.phase,self.score = "ready",None
        self.peak = self.load = self.mm = 0.
        self.bilateral = self.released = self.damaged = False
        self.force.fill(0.)
        self.collision = False

    def pick_pose(self):
        """Default benchmark estimate from a noisy fixture, not from a camera."""
        return self.start+self.offset[:2], self.yaw+self.offset[2]

    def observe(self):
        """Common task-space signals, with joint arrays kept robot-specific."""
        rot = self.d.xmat[self.arm.hand].reshape(3,3)
        xy,yaw = self.pick_pose()
        return dict(robot=self.robot,phase=self.phase,
                    tcp_m=self.d.xpos[self.arm.hand]+rot@self.arm.tcp,
                    orientation=rot@self.arm.frame.T@np.diag([1.,-1.,-1.]),
                    gap_m=self.arm.opening(),normal_N=self.force.copy(),
                    joints_rad=self.d.qpos[:self.arm.n].copy(),
                    pick_xy_m=np.asarray(xy).copy(),yaw_deg=yaw,
                    goal_xy_m=GOAL.copy())

    def grasp_geometry(self):
        """Return (TCP height, world yaw, horizontal pre-grasp offset)."""
        return .021, self.pick_pose()[1], (0.,0.)

    def plan(self, *, hover=.159, pick_lift=.159, carry_s=1.5, place_clearance=.007, pick_shift=(0., 0.),
             close_s=.82, lift_s=1.15, carry_height=.159, lift_progress=None):
        x,y = self.pick_pose()[0]
        if pick_shift != (0., 0.):
            x += pick_shift[0]
            y += pick_shift[1]
        u,v = GOAL
        h,heading,(dx,dy) = self.grasp_geometry()
        stages = [
            ("approach",(x+dx,y+dy,hover),1.6),("lower",(x,y,h),1.05),
            ("close",(x,y,h),close_s),("lift",(x,y,pick_lift),lift_s),
            ("carry",(u,v,carry_height),carry_s),("place",(u,v,h+place_clearance),1.15),
            ("release",(u,v,h+place_clearance),.62),("retreat",(u,v,.159),.92)]
        q = np.array(self.config.home)
        previous = None
        for name,p,seconds in stages:
            path = [q]
            if previous is None:
                points = [p]
                if self.config.ik_seed:
                    q = np.array(self.config.ik_seed)
            elif p==previous:
                points = []
                path.append(q)
            else:
                points = np.linspace(previous,p,30)[1:]
            for pt in points:
                q = self.arm.solve(pt,heading,q)
                path.append(q)
            previous = p
            t = np.linspace(0,1,round(seconds/DT)+1)
            if name == "lift" and lift_progress is not None:
                progress = np.asarray(lift_progress(t), dtype=float)
                if (progress.shape != t.shape or not np.all(np.isfinite(progress)) or
                        progress[0] != 0. or progress[-1] != 1. or
                        np.any(np.diff(progress) < 0.)):
                    raise ValueError("invalid lift progress")
                s = (len(path)-1)*progress
            else:
                s = (len(path)-1)*t*t*(3-2*t)
            k = np.minimum(s.astype(int),len(path)-2)
            path = np.array(path)
            yield name,path[k]+(s-k)[:,None]*(path[k+1]-path[k])

    def measure(self):
        self.force.fill(0.)
        for j,c in enumerate(self.d.contact):
            a,b = c.geom
            if b in self.parts:
                a,b = b,a
            if a not in self.parts:
                if self.m.body_weldid[self.m.geom_bodyid[a]]!=self.m.body_weldid[self.m.geom_bodyid[b]]:
                    self.collision = True
                continue
            finger = self.m.geom_bodyid[b]
            if finger not in self.arm.fingers and finger!=0:
                self.collision = True
            if finger in self.arm.fingers:
                mj.mj_contactForce(self.m,self.d,j,self.wrench)
                self.force[self.arm.fingers.index(finger)] += self.wrench[0]
        self.load = max(self.load,float(max(self.force)))
        if self.item!="cube":
            self.mm = max(self.mm,float(self.d.qpos[self.pad_q].sum()*1000))
        if self.item!="cube" and (self.load>self.limit or self.mm>MAX_MM):
            self.damaged = True
        h = float(self.d.xpos[self.body,2])
        self.peak = max(self.peak,h)
        if self.phase in ("lift","carry") and h>.075 and min(self.force)>.01:
            self.bilateral = True

    def closing_effort(self,grip,i):
        return -grip*min(1.,(i+1)/180) if self.phase=="close" else -grip

    def run(self,grip=.435):
        reason = None
        try:
            stages = list(self.plan())
        except ValueError as exc:
            if not str(exc).startswith("IK at"):
                raise
            reason,stages = "IK",[]
        for self.phase,path in stages:
            for i,(q,qd) in enumerate(zip(path[1:],np.diff(path,axis=0)/DT)):
                gap = self.arm.opening()
                if self.phase in ("approach","lower","release","retreat"):
                    effort = 150*(.064-gap)
                else:
                    effort = self.closing_effort(grip,i)
                self.arm.step(q,qd,effort)
                self.measure()
                if self.damaged:
                    reason = "damage"
                    break
                if i%8==0:
                    yield
            if self.phase=="release":
                self.released = bool(max(self.force)==0 and self.arm.opening()>.06)
            if reason:
                break
        p = self.d.xpos[self.body]
        err = float(np.linalg.norm(p[:2]-GOAL))
        speed = float(np.linalg.norm(self.d.joint("cube_free").qvel[:3]))
        if not reason:
            if self.collision:
                reason = "collision"
            elif not self.bilateral or self.peak<=.12:
                reason = "miss"
            elif not self.released or speed>=.03 or abs(p[2]-.020)>=.005 or err>=.035:
                reason = "placement"
        self.score = dict(robot=self.robot,item=self.item,seed=self.seed,
                          start=self.start.tolist(),yaw=self.yaw,success=not reason,
                          reason=reason or "pass",stage=self.phase,peak_N=round(self.load,4),
                          peak_mm=round(1000*self.peak,2),compression_mm=round(self.mm,3),
                          error_mm=round(1000*err,2),bilateral=self.bilateral,
                          released=self.released,collision=self.collision,seconds=round(self.d.time,3))
        self.phase = "done"
        if self.noisy:
            self.score["pose_error_m_deg"] = self.offset.tolist()


def group(job):
    robot,item,seeds,noisy = job
    env = Trial(robot,item)
    rows = []
    for seed in seeds:
        env.reset(seed,noisy)
        for _ in env.run():
            pass
        rows.append(env.score)
    print(robot,item,[r["reason"] for r in rows],flush=True)
    return rows


if __name__=="__main__":
    import argparse
    import json
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=3190000)
    parser.add_argument("--episodes",type=int,default=12,help="per arm and item")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--legacy",action="store_true",help="v0.19 three-arm suite")
    parser.add_argument("--noisy",action="store_true")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if min(args.episodes,args.workers)<1 or args.seed<0:
        parser.error("expected positive counts and non-negative seed")
    if args.out is None:
        args.out = Path("experiments/arms" if args.legacy else "experiments/five_arms")/("noisy.json" if args.noisy else "results.json")
    robots = ("panda","piper","ur5e") if args.legacy else tuple(ARMS)
    jobs = [(a,i,range(args.seed,args.seed+args.episodes),args.noisy) for i in ITEMS for a in robots]
    with ProcessPoolExecutor(args.workers) as pool:
        results = [r for rows in pool.map(group,jobs) for r in rows]
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(results,indent=2)+"\n")
