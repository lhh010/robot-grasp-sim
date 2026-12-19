"""Paired end-to-end SO-101 body placements from image-derived poses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.so101 import mug_two_view as vision
from robot_grasp.so101.mug_rgbd_planning import (
    CameraTrial, OUT, PickEstimate, TARGET, context, infer, summarize,
)
from robot_grasp.robots.continuous_transfer import write_json

MODES = ("primary","secondary","fused","noisy_fixture")
CONTROL_MODES = ("fixed_zero","fixed_side_yaw")
DEVELOPMENT = (5310100,5310101)
HOLDOUT = tuple(range(5340100,5340108))
CASES = (
    vision.case("clear"),
    vision.case("wide_flat",handle_shape=(1.27,.69,1.01)),
    vision.case("primary_seam","primary"),
    vision.case("separate_neighbor",neighbor=(-63,.043,.0075,.0045,.014)),
)
CONTROL_CASES = {"wide_flat","primary_seam"}
MIN_INITIAL_MM = -.1


class BodyTrial(CameraTrial):
    def reset(self,seed,noisy=True):
        super().reset(seed,noisy)
        self.fixed_geometry=False
        self.neighbor=self.neighbor_ids()
        self.neighbor_contact={}

    def grasp_geometry(self):
        if self.fixed_geometry:
            return .021,self.pick_pose()[1],(0.,0.)
        return super().grasp_geometry()

    def neighbor_ids(self):
        idx=mj.mj_name2id(self.m,mj.mjtObj.mjOBJ_BODY,"neighbor")
        return set(np.flatnonzero((self.m.geom_bodyid==idx)&(self.m.geom_contype!=0))) if idx>=0 else set()

    def initial_gap_mm(self):
        """Static geometry audit. Positive is clearance, negative penetration."""
        if not self.neighbor:
            return None
        return 1000*min(mj.mj_geomDistance(self.m,self.d,a,b,.2,None)
                        for a in self.parts if self.m.geom_contype[a] for b in self.neighbor)

    def measure(self):
        super().measure()
        touched=set()
        if self.neighbor:
            for contact in self.d.contact:
                if contact.efc_address<0:
                    continue
                a,b=map(int,contact.geom)
                if b in self.neighbor:
                    a,b=b,a
                if a not in self.neighbor:
                    continue
                if b in self.parts:
                    touched.add("cup")
                elif self.m.geom_bodyid[b]!=0:
                    touched.add("robot")
        for obj in touched:
            phase=self.neighbor_contact.setdefault(self.phase,{})
            phase[obj]=phase.get(obj,0)+1


def make_scene(c):
    with patch.object(vision.prior.bench,"Trial",BodyTrial):
        return vision.make_scene(c.scene)


def estimate_for(mode,perception):
    if mode=="fixed_zero" or mode=="fixed_side_yaw":
        xy=perception["primary"]["xy_m"]
        yaw=0. if mode=="fixed_zero" else perception["secondary"]["yaw_deg"]
        reason="center absent" if xy is None else "side heading absent"
    else:
        rec=perception[mode]
        xy,yaw,reason=rec["xy_m"],rec["yaw_deg"],rec["reason"]
    return (None,reason) if xy is None or yaw is None else (PickEstimate(*xy,yaw,0),None)


def run_job(payload):
    c,seed=payload
    e=make_scene(c)
    if e.shift_mm!=0:
        raise ValueError("benchmark requires a centered body target")
    with np.load(OUT/"actors.npz",allow_pickle=False) as f:
        trained=dict(f)
    with mj.Renderer(e.m,vision.PIXELS,vision.PIXELS) as renderer:
        image=vision.run_case(e,renderer,c,seed)
    clearance=e.initial_gap_mm()
    initial_q=e.d.qpos.copy()
    initial_m=e.d.mocap_pos.copy()
    initial_quat=e.d.mocap_quat.copy()
    results=[]
    for mode in MODES+(CONTROL_MODES if c.name in CONTROL_CASES else ()):
        vision.set_fixture(e,c.scene,seed)
        if e.d.time!=0 or not np.array_equal(e.d.qpos,initial_q) or not np.array_equal(e.d.mocap_pos,initial_m) or not np.array_equal(e.d.mocap_quat,initial_quat):
            raise RuntimeError("paired scene reset mismatch")
        base=dict(mode=mode,case=c.name,seed=seed,initial_gap_mm=clearance)
        if clearance is not None and clearance<MIN_INITIAL_MM:
            results.append(dict(base,status="invalid initial geometry",attempted=False,clean=False))
            continue
        if mode!="noisy_fixture":
            estimate,why=estimate_for(mode,image)
            if estimate is None:
                results.append(dict(base,status="perception abstention",attempted=False,
                                    clean=False,why=why,seconds=0.))
                continue
            e.visual,e.estimate=True,estimate
        e.fixed_geometry=mode in CONTROL_MODES
        xy,yaw=e.pick_pose()
        action=np.zeros(4) if e.fixed_geometry else infer(context(TARGET,"mug",xy,yaw),trained,"adapt_15")
        r=e.assay(action,"learned",0.)
        support=summarize(list(e.settle),e.released)
        label="upright" if r["success"] and support["upright_bottom_supported"] and not e.neighbor_contact else (
            "neighbor contact" if e.neighbor_contact else r["reason"] if not r["success"] else "upright support failed")
        handover=e.pre_handover
        results.append(dict(base,status=label,attempted=True,clean=label=="upright",
                            xy_used_m=list(xy),yaw_used_deg=yaw,
                            reason=r["reason"],seconds=r["seconds"],collision=r["collision"],
                            force_N=r["peak_N"],bilateral=r["bilateral"],released=r["released"],
                            force_updates=r["force_updates"],action=r["action"],command=r["command"],
                            supported=support["upright_bottom_supported"],
                            both_fingers_lost_ms=r["first_both_fingers_lost_ms"],
                            handover_parts=[] if handover is None else [f["label"] for f in handover["fingers"]],
                            handle_steps=e.handle_steps,neighbor_contact=e.neighbor_contact))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=("development","holdout"))
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2,choices=range(1,5))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    seeds=DEVELOPMENT if args.split=="development" else HOLDOUT
    jobs=[(c,seed) for c in CASES for seed in seeds]
    if args.workers==1:
        groups=list(map(run_job,jobs))
    else:
        with ProcessPoolExecutor(args.workers,mp_context=get_context("spawn")) as pool:
            groups=list(pool.map(run_job,jobs))
    for i in range(0,len(groups),6):
        write_json(args.out/f"{args.split}_{i//6+1:02}.json",sum(groups[i:i+6],[]))
    write_json(args.out/f"{args.split}_protocol.json",
               dict(seeds=list(seeds),cases=[asdict(c) for c in CASES],mode_order=MODES,
                    geometry_control_modes=CONTROL_MODES,geometry_control_cases=sorted(CONTROL_CASES),
                    camera_base="frozen v0.35",actor="adapt_15",tool="Parallel80",initial_min_mm=MIN_INITIAL_MM))


if __name__=="__main__":
    main()
