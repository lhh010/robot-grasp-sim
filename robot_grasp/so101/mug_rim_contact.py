"""Compare observed cup-body and rim contacts for fixed-downward SO-101 grasps."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import mujoco as mj
from pathlib import Path

import numpy as np

from robot_grasp.robots.continuous_transfer import OUT, TARGET, context, infer, write_json
from robot_grasp.so101.mug_upright_gate import ObservedTrial, sample, summarize

HOLDOUT=tuple(range(5050100,5050112))
DEV=tuple(range(5020100,5020106))
RIM_MM=42
BASE_CLEARANCE_M=.007
CUTOFF_MM=14.
CUT=.8

def reduce_rim(frames):
    region_names=("body","rim","handle")
    impulse=np.zeros((2,3))
    overlap=0
    for f in frames:
        per=np.zeros((2,3))
        for k,part,load,gid,name,p in f:
            label="rim" if part=="body" and name!="cube_geom" and p[2]>=CUTOFF_MM else part
            per[k,region_names.index(label)]+=load
        impulse+=per
        if np.all(per.sum(axis=1)>0) and np.all(per[:,1]>=CUT*per.sum(axis=1)):
            overlap+=1
    vals=[float(x[1]/sum(x)) if sum(x)>0 else None for x in impulse]
    verified=bool(len(frames)==30 and overlap>=24 and all(v is not None and v>=CUT for v in vals))
    return dict(frames=len(frames),rim_fraction=vals,simultaneous_rim_frames=overlap,
                normal_impulse_Ns=[dict(zip(region_names,map(float,v))) for v in impulse],
                verified_rim=verified)

class Rim(ObservedTrial):
    height=0
    def reset(self,seed,noisy=True):
        super().reset(seed,noisy)
        self.rim=None
    def grasp_geometry(self):
        h,yaw,bias=super().grasp_geometry()
        return (self.height/1000. if self.height else h),yaw,bias
    def mark_prefix(self):
        super().mark_prefix()
        self.rim=reduce_rim(self.frames)

class RimTrace(Rim):
    """Ground truth is used only for passive measurement, not for control."""

    def reset(self, seed, noisy=True):
        super().reset(seed, noisy)
        geom = self.m.geom("cube_geom")
        assert geom.type == mj.mjtGeom.mjGEOM_CYLINDER
        self.bottom_geom = geom.id
        self.events = {}
        self.saw_bilateral = False
        self.drop_streak = 0
        self.drop_start = None
        self.last_frame = None

    def measure(self):
        super().measure()
        if self.phase not in ("carry", "place", "release", "retreat"):
            return
        event = self.frame()
        if self.phase == "release" and "opening" not in self.events:
            self.events["opening"] = event
            self.events["before_opening"] = self.last_frame
        if self.phase == "carry":
            self.events["carry_end"] = event
        if self.phase == "place":
            self.events["last_place_frame"] = event
        if event["bottom"] + event["other_desk"] > .05:
            self.events.setdefault("first_loaded_desk_since_carry", event)
        if self.collision:
            self.events.setdefault("collision_flag_seen", event)
        if self.damaged:
            self.events.setdefault("damage_flag_seen", event)
        self.saw_bilateral |= bool(min(self.force) > .015)
        if self.saw_bilateral and max(self.force) < .015:
            if self.drop_streak == 0:
                self.drop_start = event
            self.drop_streak += 1
            if self.drop_streak == 10:
                self.events.setdefault("first_sustained_bilateral_loss", self.drop_start)
        else:
            self.drop_streak = 0
        self.last_frame = event

    def frame(self):
        g = self.bottom_geom
        cos_tilt = float(np.clip(abs(self.d.geom_xmat[g,8]), 0, 1))
        radius, half_height = self.m.geom_size[g,:2]
        bottom = self.d.geom_xpos[g,2] - half_height*cos_tilt - radius*np.sqrt(1-cos_tilt**2)
        return dict(sample(self), phase=self.phase, t_s=round(float(self.d.time)-.002, 3),
                    bottom_clearance_mm=float(1000*bottom),
                    measured_tcp_z_mm=float(1000*self.observe()["tcp_m"][2]),
                    jaw_N=self.force.tolist())


def run_case(job):
    seed, heights = job
    trial = RimTrace(TARGET, "mug")
    trial.reset(seed)
    obs = trial.observe()
    with np.load(OUT/"actors.npz", allow_pickle=False) as f:
        action = infer(context(TARGET, "mug", obs["pick_xy_m"], obs["yaw_deg"]), dict(f), "adapt_15")
    rows = []
    for height in heights:
        trial.reset(seed)
        trial.height = height
        result = trial.assay(action, "learned", 0.)
        pick = float(trial.grasp_geometry()[0])
        gate = summarize(list(trial.settle), trial.released)
        upright = bool(result["success"] and gate["upright_bottom_supported"])
        rows.append(dict(result, mode="rim_42" if height else "body", tested_tcp_override_mm=height or None,
                         requested_waypoints_mm=dict(pick=1000*pick, place=1000*(pick+BASE_CLEARANCE_M),
                                                     release=1000*(pick+BASE_CLEARANCE_M)),
                         contact=trial.rim, upright=gate, events=trial.events,
                         clean_upright=upright,
                         verified_rim_and_upright=bool(trial.rim and trial.rim["verified_rim"] and upright)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("development", "holdout"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    seeds = DEV if args.split == "development" else HOLDOUT
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for g in pool.map(run_case, [(s, (0,RIM_MM)) for s in seeds]) for r in g]
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out/(args.split+".json"), rows)


if __name__ == "__main__":
    main()
