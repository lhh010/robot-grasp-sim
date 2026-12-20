"""Opt-in narrower approach for known mugs and depth-observed tabletop boxes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.robots.robot_bench import DT
from robot_grasp.robots.continuous_control import decode
from robot_grasp.so101 import mug_depth_obstacles as depth

wrist, base, vision = depth.wrist, depth.base, depth.vision
GAPS = (.058,.052,.046)
RAMP_S = .42
CUP_MARGIN_MM = 1.
DEV = (5450300,5450301,5450303)
HOLDOUT = tuple(range(5480400,5480412))
CASES = (
    vision.case("clear"),
    vision.case("left_tall",neighbor=(-72,.045,.008,.005,.019)),
    vision.case("left_near_square",neighbor=(-78,.041,.006,.006,.016)),
    vision.case("right_near_square",neighbor=(78,.041,.006,.006,.016)),
    vision.case("left_close_wide",neighbor=(-82,.042,.008,.005,.0165)),
    vision.case("right_close_wide",neighbor=(82,.042,.008,.005,.0165)),
)


def commanded_gap(target,t):
    t=max(0.,min(t/RAMP_S,1.))
    return .064+(target-.064)*t*t*(3.-2.*t)


class ApproachTrial(wrist.ClearanceTrial):
    def reset(self,*args,**kwargs):
        super().reset(*args,**kwargs)
        self.approach_gap=.064
        self.approach_ticks=0
        self.premature=None
        self.actual_lower_gap_m=None

    def run(self,grip=.435):
        if self.approach_gap==.064:
            yield from super().run(grip)
            return
        step=self.arm.step
        def step_with_gap(q,qd,effort):
            if self.phase=="approach":
                wanted=commanded_gap(self.approach_gap,(self.approach_ticks+1)*DT)
                self.approach_ticks+=1
                effort=150*(wanted-self.arm.opening())
            elif self.phase=="lower":
                effort=150*(self.approach_gap-self.arm.opening())
            return step(q,qd,effort)
        # Restore method even when the original run reports IK or damage.
        with patch.object(self.arm,"step",step_with_gap):
            yield from super().run(grip)

    def measure(self):
        super().measure()
        if self.phase=="lower":
            self.actual_lower_gap_m=float(self.arm.opening())
        if self.phase not in ("approach","lower") or self.premature is not None:
            return
        w=np.empty(6)
        for j,c in enumerate(self.d.contact):
            if c.efc_address<0:
                continue
            a,b=map(int,c.geom)
            if b in self.parts:
                a,b=b,a
            if a not in self.parts or not self.m.geom_bodyid[b]:
                continue
            mj.mj_contactForce(self.m,self.d,j,w)
            if w[0]>.01:
                self.premature=dict(phase=self.phase,t_s=float(self.d.time-DT),
                       body=self.m.body(int(self.m.geom_bodyid[b])).name,normal_N=float(w[0]))
                break


def scratch_fixture(box,est):
    p=depth.estimated_fixture(box,est)
    a=np.deg2rad(est.yaw_deg/2)
    # Known 40 mm stock mug template, placed from vision, not the real mjData.
    p.d.joint("cube_free").qpos[:]=[est.x_m,est.y_m,.022,np.cos(a),0,0,np.sin(a)]
    mj.mj_forward(p.m,p.d)
    return p


def pair_matches(m,a,b):
    return ((m.geom_contype[a]&m.geom_conaffinity[b]) or (m.geom_contype[b]&m.geom_conaffinity[a]))


def check_path(e,paths,width):
    """Sample exact nominal robot waypoints plus planned smooth approach opening."""
    d=mj.MjData(e.m)
    d.qpos[:]=e.d.qpos
    d.mocap_pos[:]=e.d.mocap_pos
    d.mocap_quat[:]=e.d.mocap_quat
    obstacle=wrist.oracle_pairs(e)
    arm_geoms=sorted({b for a,b in obstacle})
    cup=[(a,b) for a in sorted(e.parts) for b in arm_geoms if pair_matches(e.m,a,b)]
    if not obstacle or not cup:
        raise RuntimeError("scratch preflight needs box and mug collision pairs")
    signs=np.asarray(e.config.signs)
    result={"box_open_mm":70.,"cup_open_mm":70.,"box_close_mm":70.}
    def update(q,gap):
        d.qpos[:e.arm.n]=q
        d.qpos[e.arm.jaws]=signs*gap/2
        mj.mj_kinematics(e.m,d)
    def minimum(pairs):
        val,g=min((mj.mj_geomDistance(e.m,d,a,b,wrist.DISTANCE_CAP_M,None),b) for a,b in pairs)
        return 1000*val,e.m.body(int(e.m.geom_bodyid[g])).name
    def record(key,pairs,phase):
        margin,body=minimum(pairs)
        if margin<result[key]:
            result[key]=margin
            result[key+"_at"]=[phase,body]
    for phase,path in paths:
        if phase in ("approach","lower"):
            for i,q in enumerate(path):
                gap=commanded_gap(width,i*DT) if phase=="approach" else width
                update(q,gap)
                for name,pairs in (("box_open_mm",obstacle),("cup_open_mm",cup)):
                    record(name,pairs,phase)
        elif phase=="close":
            for gap in (width,*[g for g in wrist.GAPS_M if g<width]):
                update(path[-1],gap)
                record("box_close_mm",obstacle,phase)
    return result


def best_narrow(e,paths):
    records={}
    for width in GAPS:
        scores={}
        for yaw,path in paths.items():
            row=check_path(e,path,width)
            records[f"{width:.3f},{yaw:g}"]=row
            if row["cup_open_mm"]>=CUP_MARGIN_MM:
                scores[yaw]=min(row["box_open_mm"],row["box_close_mm"])
        yaw=wrist.select(scores)
        if yaw is not None:
            return width,yaw,records
    return None,None,records


def trial(e,c,seed,est,action,mode,width,yaw,path):
    if yaw is None:
        return dict(mode=mode,attempted=False,clean=False,reason="no admissible route")
    vision.set_fixture(e,c.scene,seed)
    e.visual,e.estimate,e.wrist_deg,e.cached_path = True,est,yaw,path
    e.approach_gap=width
    r=e.assay(action,"learned",0.)
    upright=base.summarize(list(e.settle),e.released)["upright_bottom_supported"]
    return dict(mode=mode,attempted=True,clean=r["success"] and upright and not e.neighbor_contact and not e.premature,
                nominal_gap_mm=1000*width,lower_actual_gap_mm=None if e.actual_lower_gap_m is None else 1000*e.actual_lower_gap_m,
                delta_deg=yaw,reason=r["reason"],neighbor=e.neighbor_contact,collision=r["collision"],upright=upright,
                early_mug_contact=e.premature,first_robot_contact=e.first,peak_N=r["peak_N"])


def run_job(job,weights):
    c,seed=job
    with patch.object(vision.prior.bench,"Trial",ApproachTrial):
        e=vision.make_scene(c.scene)
    with mj.Renderer(e.m,vision.PIXELS,vision.PIXELS) as renderer:
        est,why,views,opt=depth.observe_pose_and_box(e,renderer,c,seed)
    gap=e.initial_gap_mm()
    rec=dict(case=c.name,seed=seed,initial_gap_mm=gap)
    if gap is not None and gap<0.:
        return dict(rec,status="invalid")
    if est is None:
        return dict(rec,status="cup abstention",why=why)
    status,box=opt
    action=base.infer(base.context(base.TARGET,"mug",(est.x_m,est.y_m),est.yaw_deg),weights,"adapt_15")
    args=(e,c,seed,est,action)
    stock=trial(*args,"stock",.064,0.,None)
    yaw=None
    width=None
    scores,paths,records={},{},{}
    if status=="empty":
        yaw=0.
    if status=="box":
        planning=scratch_fixture(box,est)
        scores,paths=wrist.analyze(planning,action)
        yaw=wrist.select({k:v["minimum"] for k,v in scores.items()})
        if yaw is None:
            width,newyaw,records=best_narrow(planning,paths)
    normal=stock.copy() if yaw==0. else trial(*args,"optical64",.064,yaw,paths.get(yaw))
    normal["mode"]="optical64"
    adaptive=normal.copy() if width is None else trial(*args,"narrow",width,newyaw,paths[newyaw])
    adaptive["mode"]="narrow"
    return dict(rec,status="evaluated",optical_status=status,estimate=asdict(est),action=action.tolist(),
                box=asdict(box) if box else None,baseline_scores=scores,narrow_scores=records,
                stock=stock,optical64=normal,narrow=adaptive)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("development","holdout"))
    p.add_argument("--workers",default=3,type=int,choices=range(1,5))
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    with np.load(base.OUT/"actors.npz",allow_pickle=False) as f:
        fn=partial(run_job,weights=dict(f))
    seeds=HOLDOUT if a.split=="holdout" else DEV
    jobs=[(c,s) for c in CASES for s in seeds]
    if a.workers==1:
        rows=list(map(fn,jobs))
    else:
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(fn,jobs))
    a.out.mkdir(parents=True,exist_ok=True)
    for i in range(0,len(rows),6):
        base.write_json(a.out/f"{a.split}_{i//6+1:02}.json",rows[i:i+6])
    base.write_json(a.out/(a.split+"_protocol.json"),dict(cases=[asdict(c) for c in CASES],
        seeds=seeds,gaps_m=GAPS,ramp_s=RAMP_S,cup_margin_mm=CUP_MARGIN_MM,
        box_margin_mm=wrist.MIN_MM,wrist_candidates_deg=wrist.CANDIDATES))

if __name__=="__main__":
    main()
