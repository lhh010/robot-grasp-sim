"""Audit the recorded final evaluated IK state against the configured joint bounds."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from robot_grasp.so101 import withdrawal_ik_prefix as p


def audit(rows):
    arm=p.g.Trial("so101",p.f.vision.Fixture("stop_0","box",(38,38,40))).arm
    names=[arm.m.joint(i).name for i in range(arm.n)]
    bounds=dict(zip(names,zip(arm.lo.tolist(),arm.hi.tolist())))
    joints=Counter();fail=Counter();cases=[];groups={}
    for row in rows:
        p.verify(row)
        if not row["runs"]:continue
        a,b=row["runs"];z=b["fallback"];w=b["withdrawal"]
        groups.setdefault(row["args"][-2],[]).append([int(p.v.safe(b))-int(p.v.safe(a)),int(b["collision"])-int(a["collision"]),int(b["success"])-int(a["success"])])
        if not z["diagnostic"]:continue
        d=z["diagnostic"];q=np.asarray(d["failed_q_rad"])
        clipped=[]
        for i,name in enumerate(names):
            if q[i]-arm.lo[i]<=.0035:clipped.append(name+"_lower")
            if arm.hi[i]-q[i]<=.0035:clipped.append(name+"_upper")
        joints.update(clipped);fail[str(d["failure_index"])]+=1
        case=dict(args=row["args"],failure_index=d["failure_index"],near_solver_clip=clipped,
             failed_xyz_m=d["failed_xyz_m"],residual_m=d["residual_m"],orientation_rad=d["orientation_rad"],
             initial_goal_m=d["original_goal_m"],prefix_height_m=d["prefix_height_m"],
             status=z["status"],base_safe=p.v.safe(a),candidate_safe=p.v.safe(b),
             prior_collision=a["collision"],candidate_collision=b["collision"],base_gap_mm=1000*a["gap"],candidate_gap_mm=1000*b["gap"])
        if z["status"]=="admitted":
            case.update(command_step=w["first_command"]["step"],actual_step=w["actual_start"],
                        stopped=w["stop"],status_motion=w["status"],sweep_desk_mm=1000*w["min_desk_m"],
                        sweep_object_mm=1000*w["min_object_m"],max_tcp_motion_mm=1000*w["max_tcp_motion_m"])
        cases.append(case)
    rng=np.random.default_rng(62823);blocks=np.array([np.mean(g,axis=0) for g in groups.values()])
    draws=blocks[rng.integers(0,len(blocks),(10000,len(blocks)))].mean(axis=1)
    return dict(joint_bounds_rad=bounds,near_solver_clip_rad=.0035,near_clip_counts=dict(joints),
        failures_by_waypoint=dict(fail),n_ik=len(cases),cases=cases,seed_blocks=len(blocks),
        paired_delta_95=dict(zip(("safe","collision","strict"),np.quantile(draws,[.025,.975],axis=0).T.tolist())))

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--root",type=Path,required=True);q.add_argument("--out",type=Path,required=True)
    a=q.parse_args()
    p.f.live.m.write(a.out,{s:audit(p.load(a.root/s,s)) for s in ("dev","holdout")})

if __name__=="__main__":main()
