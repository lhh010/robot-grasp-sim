"""Collect mug body, rim and handle grasp attempts with simulated contact labels."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import PREFIXES
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.household.household_learning import axial, pose_row, reset_scene
from robot_grasp.vision.rgbd import CAMERA, FOCAL, HEIGHT, WIDTH
from robot_grasp.exploration.risk_policy import describe, features, load, predict
from robot_grasp.vision.vision_env import capture

PARTS = ("body", "rim", "handle")
# Part, local x/y/z in metres, wrist yaw relative to the settled mug.
# Positive x points toward the handle; wrist yaw zero closes along local y.
CANDIDATES = dict(
    body=((0.,0.,-.004,0.),(-.005,0.,.002,0.),(0.,0.,.004,12.)),
    rim=((0.,.014,.017,0.),(0.,-.014,.017,0.),(-.009,.012,.018,30.)),
    handle=((.031,0.,0.,0.),(.028,0.,.007,0.),(.029,0.,-.004,15.)),
)
TARGETED = dict(
    rim=((0.,.014,.032,0.),(0.,-.014,.032,0.),(0.,.014,.036,0.),(.004,.014,.030,0.)),
    handle=((.038,0.,.014,0.),(.037,0.,.020,0.),(.041,0.,.012,0.),(.039,0.,.021,10.)),
)
PICK_BIAS = np.array([.0034,-.0009])
MUG=2
PHASES={"approach","lower","close","touch","press","test_load","unload",
        "probe","adjust","lift","carry","place"}


def region(geom_name, z, scale):
    if "mug_handle_" in geom_name:
        return "handle"
    if geom_name.endswith("cube_geom"):
        return "body"
    return "rim" if z >= .014*scale else "body"


class LoggedMug(Table):
    def __init__(self, scale):
        super().__init__("mug",household_scale=scale)
        self.scale=scale

    def prepare_log(self):
        self.pairs=Counter()
        self.lift_pairs=Counter()
        self.fingers_seen=[Counter(),Counter()]
        self.last_stage=None
        self.first_contact=None
        self.damage_stage=None
        self.stable=None
        self.reason_stage=None
        self.last_control_stage=None
        self.iteration=0
        self.label_force=np.zeros(6)

    def evaluate(self):
        r=super().evaluate()
        self.stable=bool(r["stable"])
        return r

    def grip(self):
        if getattr(self,"preopen",None) is not None and self.phase in ("approach","lower"):
            self.cmd=self.preopen
            return self.cmd
        if getattr(self,"force_floor",None) is not None and self.phase in ("close","probe","adjust","lift","carry","place"):
            self.target=max(self.target,self.force_floor)
        return super().grip()

    def advance(self, q, grip):
        super().advance(q,grip)
        if hasattr(self,"pairs") and self.phase not in ("withdraw","ready"):
            self.last_control_stage=self.phase

    def measure(self):
        super().measure()
        if not hasattr(self,"pairs") or self.phase not in PHASES:
            return
        self.last_stage=self.phase
        if self.broken and self.damage_stage is None:
            self.damage_stage=self.phase
        self.iteration+=1
        if self.iteration%5 and not self.broken:
            return
        R=self.d.xmat[self.cube].reshape(3,3)
        center=self.d.xpos[self.cube]
        best={}
        for j,c in enumerate(self.d.contact):
            a,b=c.geom
            if b in self.parts:
                a,b=b,a
            if a not in self.parts:
                continue
            body=self.contact_owner[b]
            if body not in self.ids:
                continue
            mj.mj_contactForce(self.m,self.d,j,self.label_force)
            force=float(self.label_force[0])
            if force < .005:
                continue
            finger=self.ids.index(body)
            geom_name=mj.mj_id2name(self.m,mj.mjtObj.mjOBJ_GEOM,a) or ""
            xyz=(c.pos-center)@R
            if finger not in best or force>best[finger][0]:
                best[finger]=(force,region(geom_name,xyz[2],self.scale),xyz.tolist())
        for i,(f,reg,pt) in best.items():
            self.fingers_seen[i][reg]+=1
            if self.first_contact is None:
                self.first_contact=dict(stage=self.phase,finger=i,region=reg,local_m=pt,normal_N=f)
        if len(best)==2:
            key="/".join(best[i][1] for i in range(2))
            self.pairs[key]+=1
            if self.phase in ("lift","carry") and center[2]>.075:
                self.lift_pairs[key]+=1


def to_pose(center,R,scale,local):
    pos=center+R@(scale*np.asarray(local[:3]))
    body_yaw=np.degrees(np.arctan2(R[1,0],R[0,0]))
    yaw=float(axial(body_yaw+local[3]))
    return np.r_[pos[:2]-PICK_BIAS,yaw,pos[2],0.]


def roll(env,seed,part,k,mode,profile="standard"):
    env.__dict__.pop("pairs",None)
    reset_scene(env,MUG,seed,env.scale)
    mug=env.bodies[MUG]
    center=env.d.xpos[mug].copy()
    R=env.d.xmat[mug].reshape(3,3).copy()
    local=(TARGETED if profile=="targeted" else CANDIDATES)[part][k]
    env.preopen=(54. if part=="rim" else 48.) if profile=="targeted" else None
    env.force_floor=.69 if profile=="targeted" and part=="handle" else None
    pose=to_pose(center,R,env.scale,local)
    physical=[*(pose[:2]+PICK_BIAS),pose[3]]
    p,c=pose_row(pose,"mug")
    env.order=mode
    env.prepare_log()
    scan={"forecast":describe(predict(load(),[features(p,c,0.,None)])[0])}
    env.scans.append(scan)
    for _ in env.run_pick([p],c,1,body_index=MUG):
        pass
    row=env.log[-1]
    reason=row["reason"]
    first=("plan" if reason=="IK" else env.damage_stage if reason=="damage" else
           env.last_control_stage if reason!="pass" else None)
    touch=scan.get("exploration",{})
    actual=dict(env.lift_pairs)
    expected=f"{part}/{part}"
    return dict(scene_id=f"mug-{seed}",seed=seed,scale=env.scale,part=part,candidate=k,
                mode=mode,profile=profile,preopen_ctrl=env.preopen,force_floor_N=env.force_floor,local_target=list(local),grasp_xyz_m=physical,
                wrist_yaw_deg=float(pose[2]),closing_axis_deg=float(axial(pose[2]+90)),
                oracle_generated=True,reason=reason,failure_stage=first,
                placed=reason=="pass",target_pair_on_lift=actual.get(expected,0)>=3,
                target_pair_any=env.pairs.get(expected,0)>=3,
                part_success=reason=="pass" and actual.get(expected,0)>=3,
                peak_N=row["peak_N"],lift_peak_m=float(env.peak),duration_s=row["duration"],
                compression_peak_mm=float(env.max_mm),stable=env.stable,
                bilateral_lift=bool(env.bilateral),damaged=bool(env.broken),
                probe_cycles=len(touch.get("cycles",[])),first_contact=env.first_contact,
                finger_regions=list(map(dict,env.fingers_seen)),
                bilateral_pairs=dict(env.pairs),lift_pairs=actual)


def scene_worker(job):
    split,seed,scale,paired,k_count=job
    env=LoggedMug(scale)
    reset_scene(env,MUG,seed,scale)
    with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
        rgb,depth=capture(renderer,env,seed)
    # Calibrated metres encoded as unsigned 0.1 mm; zero denotes missing pixels.
    depth=np.where(np.isfinite(depth),depth,0)
    depth=np.rint(np.clip(depth,0,6.5535)*10000).astype(np.uint16)
    if split.startswith("targeted"):
        rows=[dict(split=split,**roll(env,seed,p,k,"risk","targeted"))
              for p in ("rim","handle") for k in range(k_count)]
    else:
        rows=[dict(split=split,**roll(env,seed,p,k,mode))
          for p in PARTS for k in range(k_count)
          for mode in (("risk","adaptive") if paired and k==0 else ("risk",))]
    print(split,seed,scale,[(p,sum(r["part_success"] for r in rows if r["part"]==p),
                             sum(r["placed"] for r in rows if r["part"]==p)) for p in PARTS],flush=True)
    return rows,rgb,depth


def summarize(rows):
    return {split:{p:{"n":len(s),"placed":sum(r["placed"] for r in s),
                       "part_success":sum(r["part_success"] for r in s),
                       "part_contact":sum(r["target_pair_any"] for r in s),
                       "reasons":dict(Counter(r["reason"] for r in s))}
                   for p in PARTS for s in [[r for r in rows if r["split"]==split and r["part"]==p]]}
            for split in sorted({r["split"] for r in rows})}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--targeted",action="store_true",help="rim and handle with narrower approach aperture")
    p.add_argument("--pilot",action="store_true",help="four targeted check seeds, excluded from training and holdout")
    a=p.parse_args()
    jobs=([("smoke",400000,.94,False,3)] if a.smoke else
          [("legacy",400000+i,(.94,1.09)[i%2],False,1) for i in range(10)] +
          [("train",870000+i,(.91,.98,1.04)[i%3],False,3) for i in range(12)] +
          [("holdout",970000+i,(.95,1.08)[i%2],True,3) for i in range(8)])
    if a.targeted:
        jobs=([("targeted_smoke",480000,.97,False,4)] if a.smoke else
              [("targeted_train",1070000+i,(.91,.98,1.04)[i%3],False,4) for i in range(9)] +
              [("targeted_holdout",1170000+i,(.95,1.08)[i%2],False,4) for i in range(6)])
    if a.pilot:
        jobs=[("targeted_pilot",580000+i,(.94,1.02)[i%2],False,4) for i in range(4)]
    a.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context("spawn")) as pool:
        results=list(pool.map(scene_worker,jobs))
    rows=[row for data,_,_ in results for row in data]
    np.savez_compressed(a.out/"frames.npz",scene_id=[data[0]["scene_id"] for data,_,_ in results],
                        rgb=np.stack([rgb for _,rgb,_ in results]),depth_0p1mm=np.stack([d for _,_,d in results]),
                        focal_px=FOCAL,camera_xyz_m=CAMERA)
    (a.out/"attempts.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")
    keys=("scene_id","split","seed","scale","part","candidate","mode","profile","preopen_ctrl","reason","failure_stage",
          "placed","damaged","part_success","target_pair_any","target_pair_on_lift","peak_N",
          "lift_peak_m","duration_s","probe_cycles")
    with (a.out/"attempts.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    summary=summarize(rows)
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
