"""Bounded task-space continuous grasp policy on the unchanged v0.20 physics."""
import numpy as np

from robot_grasp.robots.robot_bench import DT, Trial

# Normalized actions map to approach azimuth, height, nominal force and slip gain.
DEFAULT = np.array([0., 0., (.435-.46)/.12, -1.])


def decode(action):
    a = np.asarray(action, float)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError("expected four finite continuous commands")
    yaw, height, force, slip = np.clip(a, -1., 1.)
    return float(20*yaw), float(.021+.009*height), float(.46+.12*force), float(.09*(slip+1))


class ContinuousTrial(Trial):
    def reset(self, seed, noisy=False):
        super().reset(seed, noisy)
        self.commands = []
        self.trace = []
        self.slip_ema = self.normal_ema = self.gap_speed = 0.
        self.control = 0.
        self.last_gap = self.arm.opening()
        self.max_slip = 0.
        self.n_slip = 0
        self.phase_updates = 0

    def grasp_geometry(self):
        azimuth, h, _, _ = self.action
        yaw = self.yaw+self.offset[2]
        # A bounded oblique descent correlated with the chosen yaw residual.
        # Pitch and roll remain fixed by the IK adapter (including 5-DOF SO-101).
        normal = np.deg2rad(yaw)
        distance = .010*azimuth/20
        return h, yaw+azimuth, (distance*np.cos(normal), distance*np.sin(normal))

    def slip_speed(self):
        # Elliptic contact constraints: normal then two tangential velocity components.
        # Read only object-to-finger contacts. No access to mass/friction/body pose.
        speeds = []
        for c in self.d.contact:
            a,b = c.geom
            if b in self.parts:
                a,b = b,a
            k = c.efc_address
            if (a in self.parts and int(self.m.geom_bodyid[b]) in self.arm.fingers
                    and c.dim >= 3 and k >= 0):
                speeds.append(float(np.hypot(*self.d.efc_vel[k+1:k+3])))
        return float(np.median(speeds)) if speeds else 0.

    def closing_effort(self, grip, i):
        _,_,_,gain = self.action
        if not self.feedback:
            return super().closing_effort(grip,i)
        # 50 Hz residual controller on top of the same position servos and force ramp.
        if i % 10 == 0:
            ramp = min(1., (i+1)/180) if self.phase == "close" else 1.
            normal = float(max(self.force))
            gap = self.arm.opening()
            self.gap_speed = (gap-self.last_gap)/(10*DT)
            self.last_gap = gap
            self.normal_ema = .6*self.normal_ema+.4*normal
            v = self.slip_speed() if self.phase in ("lift","carry","place") else 0.
            self.slip_ema = .6*self.slip_ema+.4*min(.10,v)
            self.max_slip = max(self.max_slip,v)
            danger = float(np.clip((self.slip_ema-.003)/.024,0,1))
            if min(self.force)<.015 or self.gap_speed > .025:
                danger *= .4
            self.n_slip += int(danger>.2)
            # Use category threshold as a safety prior (same category input as v0.20);
            # applied effort is not actual contact force, and this is not a force guarantee.
            soft_limit = .84*self.limit if self.item!="cube" else 1.2
            unload = .40*max(0., self.normal_ema-soft_limit)
            target = np.clip(grip*ramp+gain*danger-unload, 0., .64)
            self.control = float(np.clip(target,self.control-.027,self.control+.027))
            self.phase_updates += 1
            self.commands.append(self.control)
            self.trace.append(dict(t_s=round(float(self.d.time),3),phase=self.phase,
                                   command_N=self.control, left_N=float(self.force[0]),
                                   right_N=float(self.force[1]), slip_m_s=v,
                                   slip_signal=danger, boost_N=gain*danger, unload_N=unload))
        return -self.control

    def run_policy(self, action, *, feedback=True):
        self.action = decode(action)
        self.feedback = feedback
        yield from self.run(self.action[2])
        self.score.update(
            action=np.asarray(action,float).tolist(),
            command=dict(yaw_offset_deg=self.action[0], grasp_height_m=self.action[1],
                         nominal_N=self.action[2], slip_gain_N=self.action[3]),
            feedback=feedback, force_updates=self.phase_updates, slip_updates=self.n_slip,
            max_slip_m_s=round(self.max_slip,6),
            effort_range_N=([round(min(self.commands),4), round(max(self.commands),4)]
                            if self.commands else None),
        )

    def evaluate(self, action, *, feedback=True):
        list(self.run_policy(action,feedback=feedback))
        return self.score
