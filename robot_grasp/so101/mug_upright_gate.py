"""Read-only mug upright/support outcome, separate from legacy scoring."""
from collections import deque
import json

import mujoco as mj
import numpy as np

from robot_grasp.robots.robot_bench import DT, GOAL
from robot_grasp.so101.mug_footprint import FootprintTrial
from robot_grasp.robots.continuous_transfer import OUT, TARGET, context, infer

WINDOW = 50


def sample(e):
    m,d=e.m,e.d
    p=d.xpos[e.body]
    up=d.xmat[e.body].reshape(3,3)[2,2]
    desk=m.geom("desk").id
    bottom=m.geom("cube_geom").id
    assert bottom in e.parts and m.geom(bottom).type == mj.mjtGeom.mjGEOM_CYLINDER
    forces={"bottom":0., "other_desk":0., "jaw":0.}
    vec=np.empty(6)
    for j,c in enumerate(d.contact):
        a,b=map(int,c.geom)
        if b in e.parts: a,b=b,a
        if a not in e.parts or c.efc_address<0: continue
        if b==desk:
            key="bottom" if a==bottom else "other_desk"
        elif m.geom_bodyid[b] in e.arm.fingers:
            key="jaw"
        else:
            continue
        mj.mj_contactForce(m,d,j,vec)
        forces[key]+=float(vec[0])
    mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_XBODY,e.body,vec,0)
    return dict(tilt_deg=float(np.rad2deg(np.arccos(np.clip(up,-1,1)))),
                omega_rad_s=float(np.linalg.norm(vec[:3])),
                speed_m_s=float(np.linalg.norm(vec[3:])),
                root_z_m=float(p[2]), error_m=float(np.linalg.norm(p[:2]-GOAL)), **forces)


def summarize(rows,released):
    rest=lambda r:(r["tilt_deg"]<=15 and r["omega_rad_s"]<.15 and r["speed_m_s"]<.03
                   and r["error_m"]<.035 and abs(r["root_z_m"]-.02)<.005
                   and r["bottom"]>.05 and r["bottom"]>=4*r["other_desk"] and r["jaw"]<.01)
    return dict(upright_bottom_supported=bool(released and len(rows)==WINDOW and all(map(rest,rows))),
                samples=len(rows), window_s=len(rows)*DT,
                max_tilt_deg=max(r["tilt_deg"] for r in rows) if rows else None,
                final=rows[-1] if rows else None)


class ObservedTrial(FootprintTrial):
    def reset(self,seed,noisy=True):
        super().reset(seed,noisy)
        self.settle=deque(maxlen=WINDOW)
    def measure(self):
        super().measure()
        if self.phase=="retreat": self.settle.append(sample(self))


def control_pose(side):
    """Evaluator-only fixture; not a successful grasp/release rollout."""
    e=FootprintTrial(TARGET,"mug"); e.reset(4900103)
    d,m=e.d,e.m
    quat=[2**-.5,2**-.5,0.,0.] if side else [1.,0.,0.,0.]
    d.joint("cube_free").qpos[:]=[*GOAL,.022,*quat]
    mj.mj_forward(m,d)
    q=np.zeros(e.arm.n)
    window=deque(maxlen=WINDOW)
    for _ in range(800):
        e.arm.step(e.config.home,q,0.)
        window.append(sample(e))
    old=window[-1]
    return dict(legacy_pose_checks=bool(old["error_m"]<.035 and abs(old["root_z_m"]-.02)<.005
                                       and old["speed_m_s"]<.03),
                settled=summarize(list(window),True))


if __name__=="__main__":
    seed=4900202
    e=ObservedTrial(TARGET,"mug"); plain=FootprintTrial(TARGET,"mug")
    for env in (e,plain): env.reset(seed)
    o=e.observe()
    with np.load(OUT/"actors.npz",allow_pickle=False) as f:
        action=infer(context(TARGET,"mug",o["pick_xy_m"],o["yaw_deg"]),dict(f),"adapt_15")
    observed=e.assay(action,"learned",0.)
    assert observed==plain.assay(action,"learned",0.)
    runs={"centered_replay":dict(legacy_pass=observed["success"],settled=summarize(list(e.settle),e.released)),
          "upright_fixture":control_pose(False),"side_fixture":control_pose(True)}
    assert runs["centered_replay"]["legacy_pass"] and runs["centered_replay"]["settled"]["upright_bottom_supported"]
    assert runs["upright_fixture"]["settled"]["upright_bottom_supported"]
    assert runs["side_fixture"]["legacy_pose_checks"] and not runs["side_fixture"]["settled"]["upright_bottom_supported"]

    print(json.dumps(runs,indent=2))
