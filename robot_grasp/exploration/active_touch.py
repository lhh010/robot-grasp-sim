"""Force-limited pre-grasp palpation. No object state or material lookup."""
import numpy as np

from robot_grasp.core.lab import TARGET

TOUCH_LIMIT = .50
MM_LIMIT = 4.5


def explore(env,close,lift,record,pressure=.32,repeat=False):
    # Small vertical excursion along the already checked 4 mm probe path.
    # At 0.32 N this tests tangential load before committing to full closure.
    q = close[0]
    dz = (lift[-1]-q)*.20
    start = env.d.time
    log = record["touch"] = {}
    reason = None
    for phase,target,n,low,high in (
        ("touch",.14,120 if repeat else 570,0,0), ("press",pressure,170,0,0),
        ("test_load",pressure,140,0,1), ("unload",.16,150,1,0)):
        env.phase,env.target = phase,target
        samples = []
        for i in range(1,n+1):
            t = min(i/(n*.75),1.)
            path = q+dz*(low+(high-low)*t*t*(3-2*t))
            env.advance(path,env.grip())
            env.measure()
            if env.broken or env.contacts_other or env.peak_force>TOUCH_LIMIT or env.max_mm>MM_LIMIT:
                reason = "damage" if env.broken else "contact" if env.contacts_other else "touch_limit"
                break
            if i>n-25:
                # Read contact shear without advancing the noisy carry bus.
                samples.append([*env.force,env.compression,env.contact_shear()])
            if i%10==0:
                env.history.append((env.d.time,*env.force))
                yield
        if reason:
            break
        log[phase] = np.mean(samples,axis=0).tolist()
        # A small alignment error can leave one pad unloaded at light pressure.
        if max(log[phase][:2])<.025:
            reason = "no_touch"
            break
    log.update(seconds=round(env.d.time-start,4),peak=env.peak_force,mm=env.max_mm,
               result=reason or "ok")
    env.target = TARGET
    return reason
