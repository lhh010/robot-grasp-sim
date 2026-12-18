"""Multi-directional Panda grasps for the unchanged household mug."""
import numpy as np
import mujoco as mj
from robot_grasp.core.grasp import DOWN, HOME
from robot_grasp.core.lab import rotation
from robot_grasp.household.mug_grasp_samples import LoggedMug, MUG, PICK_BIAS
from robot_grasp.household.household_learning import axial, run


class Directional(LoggedMug):
    def trajectory(self):
        x,y = self.start + PICK_BIAS
        h = self.pick_height

        gx,gy = self.goal + self.offset
        a = self.yaw
        pose = np.array([x,y,h])
        rot = rotation(a,self.pitch,getattr(self,"roll",0.)) @ DOWN
        mj.mju_mat2Quat(self.target_quat,rot.ravel())
        top = np.array([x,y,.17])
        via = pose - rot[:,2]*.028
        drop = np.array([gx,gy,h+getattr(self,"drop_gap",.009)])
        stages = [('approach',top,1.75),('lower',via,.8),('lower',pose,.55),
                  ('close',pose,getattr(self,'close_time',1.65)),('probe',pose+[0,0,.004],.36),
                  ('adjust',pose+[0,0,.004],.4),('lift',top,1.28),
                  ('carry',np.array([gx,gy,.17]),1.5),('place',drop,1.28),
                  ('release',drop,.8),('retreat',drop-rot[:,2]*.03,.55),
                  ('retreat',np.array([gx,gy,.17]),.8)]
        q, prev = HOME.copy(), None
        for name,dest,seconds in stages:
            path = [q]
            for point in ([dest] if prev is None else np.linspace(prev,dest,25)[1:]):
                q = self.solve(point,q)
                path.append(q)
            yield name,np.array(path),round(seconds/self.m.opt.timestep)
            prev = dest

    def grip(self):
        if self.phase in ('close','probe','adjust','lift','carry','place') and self.guard:
            if self.phase == 'close':
                self.target = .54
            else:
                self.target = self.base_force + self.boost
            error = self.target - self.force.max()
            rate = np.clip(420*error,-140,74)
            self.cmd = np.clip(self.cmd-rate*self.m.opt.timestep,0,255)
            return self.cmd
        return super().grip()

    def sense(self):
        x = super().sense()
        if self.guard and self.use_boost:
            self.boost = float(np.clip(.025 + .04*x[0]+.03*x[3],0,.075))
        return x


def trial(env,seed,obs,action,guard=True,use_boost=True):
    center,yaw,scale = obs
    _,x,z,angle,pitch,opening,env.base_force = action
    env.offset = rotation(yaw)[:2,0]*x*.001*scale
    env.pitch = pitch if abs(axial(yaw+angle)-yaw-angle)<90 else -pitch
    env.preopen = opening
    env.guard = guard
    env.use_boost = use_boost
    env.boost = 0.
    env.prepare_log()
    pose = [*(center+env.offset-PICK_BIAS),axial(yaw+angle),.04*scale+.001*z,0]
    outcome = run(env,MUG,seed,env.scale,pose,"mug","risk")
    return dict(**outcome,stage=env.last_control_stage,peak_mm=round(env.peak*1000,2),
                pairs=dict(env.pairs),lift=dict(env.lift_pairs),probe=env.log[-1]["probe"])
