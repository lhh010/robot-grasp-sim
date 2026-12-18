"""Planar push-grasp lookahead and physical Panda fingertip sweeps."""
from dataclasses import replace

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import SHAPES, axes, candidates, center, half, separation
from robot_grasp.core.grasp import HOME, START, DOWN
from robot_grasp.core.lab import LIMIT, rotation

MAX_PUSHES = 2
STOP_FORCE = LIMIT - .11


def moved(p, displacement):
    return replace(p, x=float(p.x+displacement[0]), y=float(p.y+displacement[1]))


def plan_push(poses, attempts, previous):
    """Search for the smallest robust push opening a collision-free grasp."""
    if candidates(poses, attempts):
        return None
    return max(push_options(poses,attempts,previous),key=lambda v:v["score"],default=None)


def push_options(poses, attempts, previous, include_partial=False):
    """Shared sweep checks. A learned policy can also consider multi-step moves."""
    if len(previous)>=MAX_PUSHES or len(poses)<2 or any(p.shape not in SHAPES for p in poses):
        return []
    failed = {s["target"] for s in previous if s["reason"]!="pushed"}
    options = []
    for i,p in enumerate(poses):
        if p.shape in failed or attempts.get(p.shape,0)>=2 or abs(p.yaw)>45:
            continue
        others = [q for j,q in enumerate(poses) if i!=j]
        for axis, direction in enumerate(axes(p.yaw)):
            for sign in (-1,1):
                u = sign*direction
                # Allow for the closed fingers and wrist tracking error.
                rear = -(half(p)[axis]+.022)*u
                for mm in range(20,101,10):
                    end = mm*.001*u
                    dest = moved(p,end)
                    if np.any(abs(center(dest)-START)+abs(axes(p.yaw).T)@half(p)>[.139,.113]):
                        break
                    sweep_size = half(p).copy()
                    sweep_size[axis] += mm*.0005
                    tool_size = np.array([.016,.016])
                    stroke = end+.013*u
                    tool_size[axis] += np.linalg.norm(stroke)/2
                    mid = moved(p, rear+stroke/2)
                    if any(separation(moved(p,end/2),q,sweep_size)<.004 or
                           separation(mid,q,tool_size)<.004 for q in others):
                        break
                    outcomes = []
                    for err in (-.006,0,.004):
                        future = list(poses)
                        future[i] = moved(p,end+err*u)
                        moves = candidates(future,attempts)
                        outcomes.append(len(set(m["index"] for m in moves)))
                    if min(outcomes)==0 and not include_partial:
                        continue
                    repeats = sum(s["target"]==p.shape for s in previous)
                    score = 100*min(outcomes)-mm-20*axis-35*repeats-15*(p.shape=='round')
                    options.append(dict(index=i,axis=axis,sign=sign,mm=mm,
                        target=p.shape, direction=u.tolist(), predicted=min(outcomes), score=score))
    return options


def trajectory(env, p, action):
    u = np.asarray(action["direction"])
    edge = center(p)-half(p)[action["axis"]]*u+np.array([.0034,-.0009])
    start = edge-.022*u
    stop = edge+(action["mm"]*.001-.009)*u
    yaw = p.yaw
    mj.mju_mat2Quat(env.target_quat,(rotation(yaw)@DOWN).ravel())
    q = HOME.copy()
    stages = []
    prior = None
    # Rise slightly during contact to avoid loading the object against the table.
    for name,xy,z,seconds in [
        ("align",start,.16,1.6),("descend",start,.014,1.25),
        ("touch",edge-.004*u,.025,5.),("push",stop,.032,action["mm"]*.105)]:
        xyz = np.r_[xy,z]
        points = [xyz] if prior is None else np.linspace(prior,xyz,26)[1:]
        path = [q]
        for point in points:
            q = env.solve(point,q)
            path.append(q)
        path = np.array(path)
        n = round(seconds/env.m.opt.timestep)
        t = np.arange(1,n+1)/n
        s = t*t*(3-2*t)*(len(path)-1)
        k = np.minimum(s.astype(int),len(path)-2)
        stages.append((name,path[k]+(s-k)[:,None]*(path[k+1]-path[k])))
        prior = xyz
    return stages


def execute(env, poses, action):
    p = poses[action["index"]]
    env.target_name = p.shape
    env.bind(SHAPES.index(p.shape))
    env.prepare_control(0)
    before = env.d.xpos[env.bodies,:2].copy()
    start = env.d.time
    reason = None
    try:
        path = trajectory(env,p,action)
    except RuntimeError as exc:
        if "IK did not converge" not in str(exc):
            raise
        reason, path = "IK", []
    for phase, qs in path:
        env.phase = phase
        for i,q in enumerate(qs):
            env.advance(q,0.)
            env.measure()
            if env.peak_force>STOP_FORCE or env.broken or env.contacts_other:
                reason = "damage" if env.broken else ("contact" if env.contacts_other else "force")
                break
            if i%10==0:
                env.history.append((env.d.time-start,*env.force))
                yield
        if reason:
            break
    if path:
        # Back off before raising the closed fingers, even on an aborted push.
        env.phase = "backoff"
        q = env.d.ctrl[:7].copy()
        # Retract from the command pose. Reapplying wrist sag here can press
        # down on the object while the fingers are still in contact.
        env.ik.qpos[:7] = q
        mj.mj_kinematics(env.m,env.ik)
        point = env.ik.xpos[env.hand]+env.ik.xmat[env.hand].reshape(3,3)@env.tcp
        point[:2] -= .009*np.asarray(action["direction"])
        high = point.copy()
        high[2] = .16
        for target,n in ((point,200),(high,550),(None,700)):
            dest = HOME if target is None else env.solve(target,q)
            for i in range(1,n+1):
                t=i/n
                env.advance(q+(dest-q)*t*t*(3-2*t),0. if target is not None else 255.)
                env.measure()
                if i%10==0:
                    yield
            q = dest
        yield from env.move_open(HOME,150)
    if env.broken:
        reason = "damage"
        env.attempts[p.shape]=2
    elif env.contacts_other:
        reason = "contact"
    delta = env.d.xpos[env.bodies,:2]-before
    along = float(delta[env.index]@action["direction"])*1000
    if not reason:
        reason = "pushed" if along>3 and env.peak_force>0 else "miss"
    env.log.append(dict(kind="push", target=p.shape, choice=action, reason=reason,
        contacts=[SHAPES[j] for j in sorted(env.contacts_other)],
        other_motion_mm=round(float(max(np.delete(np.linalg.norm(delta,axis=1),env.index)))*1000,3),
        achieved_mm=round(along,2),peak_N=round(env.peak_force,4),
        duration=round(env.d.time-start,3)))
