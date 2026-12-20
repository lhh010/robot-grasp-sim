"""Trace the two v0.45 Windows-sensitive mug comparisons without a replay policy change."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import yaw_ik_guard as guard

WINDOWS_SENSITIVE = (5570100, 5570108)
DRAW = 1


class TraceTrial(guard.ct.ContinuousTrial):
    def reset(self, seed, noisy=False):
        super().reset(seed, noisy)
        self.first_counted_contact = None

    def measure(self):
        was_collision = self.collision
        super().measure()
        if was_collision or not self.collision:
            return
        hits = []
        for i,c in enumerate(self.d.contact):
            a,b = c.geom
            if b in self.parts:
                a,b=b,a
            a_body, b_body = self.m.geom_bodyid[a], self.m.geom_bodyid[b]
            if a not in self.parts:
                forbidden = self.m.body_weldid[a_body]!=self.m.body_weldid[b_body]
            else:
                forbidden = b_body not in self.arm.fingers and b_body!=0
            if forbidden:
                wrench=np.zeros(6)
                mj.mj_contactForce(self.m,self.d,i,wrench)
                hits.append(dict(geom=[self.m.geom(g).name for g in (a,b)],
                                 body=[self.m.body(k).name for k in (a_body,b_body)],
                                 normal_N=float(wrench[0])))
        if not hits:
            raise RuntimeError("Collision flag has no matching contact")
        self.first_counted_contact=dict(stage=self.phase,seconds=float(self.d.time),hits=hits)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    weights,fits=guard.inputs()
    trial=TraceTrial(guard.ct.TARGET,"mug")
    rows=[]
    for seed in WINDOWS_SENSITIVE:
        trial.reset(seed,True)
        obs=trial.observe()
        ctx=guard.ct.context(guard.ct.TARGET,"mug",obs["pick_xy_m"],obs["yaw_deg"])
        name=f"yaw_nopose_{DRAW}"
        base=guard.ct.infer(ctx,weights,name)
        adjusted,_=guard.yaw.adjust(ctx,"mug",base,fits[DRAW],weights["source"],weights[name])
        for lane,action in (("base",base),("adjusted",adjusted)):
            trial.reset(seed,True)
            rows.append(dict(trial.evaluate(action),mode=lane,first_counted_contact=trial.first_counted_contact))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    guard.ct.write_json(args.out,rows)


if __name__=="__main__":
    main()
