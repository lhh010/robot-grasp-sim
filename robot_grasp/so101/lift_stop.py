"""Paired SO-101 loss-of-contact guard at the lift/carry boundary."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import fresh_contact as f

SIZES = {"dev": ((34,32),(47,45)), "holdout": ((31,29),(41,40),(51,53))}
SEEDS = {"dev":range(6201000,6201002),"holdout":range(6200100,6200108)}
MASSES = (90,210)
WINDOW = 50


def empty(forces):
    a = np.asarray(forces)
    return bool(a.shape==(WINDOW,2) and np.all((a>=0)&(a<=.01)))


class Trial(f.live.Trial):
    def execute(self,paths):
        # Only mutate the private queue after the last lift contact has arrived.
        self.queue = list(paths)
        self.tail = deque(maxlen=WINDOW)
        self.rest = deque(maxlen=WINDOW)
        self.prefix_digest = hashlib.sha256()
        self.boundary = None
        self.steps = 0
        self.stop = False
        self.lift_end = len(dict(paths)["lift"])-1
        return super().execute(self.queue)

    def sample_control(self,phase):
        return super().contact_sample(phase)

    def should_stop(self):
        return self.enabled and empty(self.tail)

    def contact_sample(self,phase):
        force,desk,bad = self.sample_control(phase)
        self.steps += 1
        d = self.d
        if self.boundary is None:
            digest = f.p.pick.support.state_digest(d.qpos,d.qvel,d.ctrl)
            self.prefix_digest.update(bytes.fromhex(digest))
        if phase=="lift":
            self.tail.append(force.tolist())
            if self.count["lift"]==self.lift_end:
                self.stop = self.should_stop()
                self.boundary = dict(prefix=self.prefix_digest.hexdigest(),forces=list(self.tail),
                    rise=float(d.xpos[self.body,2])-self.initial_z,desk=float(desk))
                if self.stop:
                    paths = dict(self.queue)
                    pos = paths["lift"][-1]
                    idx = list(paths).index("lift")+1
                    self.queue[idx:] = [(k,np.tile(pos,(len(paths[k]),1))) for k in ("release","retreat")]
        if phase=="retreat":
            speed = np.linalg.norm(d.joint("cube_free").qvel[:3])
            self.rest.append([float(desk),float(speed)])
        return force,desk,bad

    def measure_grip(self,obs,paths,enabled):
        self.enabled = enabled
        run = super().measure_grip(obs,paths,"combined")
        r = run["result"]
        return dict(boundary=self.boundary,stop=self.stop,steps=self.steps,
                    trajectory=r["trajectory_sha256"],decisions=run["decision"],switch=run["switch"],
                    success=r["success"],collision=r["collision"],contacts_bad=r["collisions"],
                    peak=r["peak_finger_N"],
                    released=r["release"]["released"],rest=list(self.rest),gap=self.separation(),
                    xy_mm=1000*float(np.linalg.norm(self.d.joint("cube_free").qpos[:2]-obs["qpos"][:2])))


def simulate(shape,w,h,seed,mass,*,trial_type=Trial):
    item = f.vision.Fixture("stop_0",shape,(w,w,h))
    key = "90g_mu1.0"
    model,data = f.live.begin(item,key)
    body = model.geom_bodyid[model.geom("shape").id]
    model.body_inertia[body] *= mass/90
    model.body_mass[body] = mass/1000
    mj.mj_setConst(model,data)
    with mj.Renderer(model,height=f.vision.PIXELS,width=f.vision.PIXELS) as renderer:
        obs,exposures,_ = f.live.observe(item,seed,0,"clean",model,data,renderer)
    frames,_ = f.a.frames_of(obs,exposures,"clean",0)
    _,old = f.a.observe_plan(frames)
    plan,reason = f.fresh(old,frames[old["frame"]])
    if reason!="complete" or plan["frame"]!=0:
        raise ValueError("expected clean observation")
    obs.update(candidate=plan["candidate"],observation=f.vision.propose(plan["image"]),
               depth_sha256=f.a.sha(plan["image"]))
    trial = trial_type("so101",item)
    trial.models = f.s.frozen()
    arm = f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=(False,True))
    return dict(args=[shape,w,h,seed,mass],model=f.s.DIGEST,depth=obs["depth_sha256"],
                status=arm["status"],runs=arm["values"].get(key,[]))


def verify(row):
    if row["model"]!=f.s.DIGEST:
        raise ValueError("unexpected weights")
    if row["status"]!="admitted":
        if row["runs"] or row["status"] not in ("overlap_reject","geometry_reject","ik_reject"):
            raise ValueError("inconsistent preflight")
        return None
    a,b = row["runs"]
    boundary = a["boundary"]
    if any(bool(x["contacts_bad"])!=x["collision"] for x in (a,b)):
        raise ValueError("inconsistent collision evidence")
    if any(a[k]!=b[k] for k in ("boundary","decisions","switch","mass","inertia")):
        raise ValueError("different prefix")
    if len(boundary["forces"])!=WINDOW or a["mass"]!=row["args"][-1]/1000:
        raise ValueError("invalid assignment")
    stop = empty(boundary["forces"])
    if a["stop"] or b["stop"]!=stop or (not stop and a!=b):
        raise ValueError("intervention mismatch")
    if a["steps"]-b["steps"]!=1325*int(stop) or (stop and b["success"]):
        raise ValueError("invalid terminal state")
    failed = boundary["rise"]<.01 and boundary["desk"]>.1
    rest = b["rest"]
    settled = len(rest)==WINDOW and all(load>.1 and speed<=.01 for load,speed in rest)
    good = settled and b["released"] and b["gap"]>=.05 and not b["collision"]
    return dict(failed=failed,stop=stop,miss=failed and not stop,false_stop=stop and not failed,
                unsafe_exit=stop and not good,base_success=a["success"],guard_success=b["success"],
                lost=a["success"] and not b["success"],base_collision=a["collision"],
                guard_collision=b["collision"],new_collision=b["collision"] and not a["collision"],
                base_peak=a["peak"],guard_peak=b["peak"],base_xy=a["xy_mm"],guard_xy=b["xy_mm"],
                saved_ms=2*(a["steps"]-b["steps"]),gap_mm=1000*b["gap"])


def jobs(split):
    return [(shape,w,h,seed,mass) for shape in f.s.SHAPES for mass in MASSES
            for w,h in SIZES[split] for seed in SEEDS[split]]


def summarize(rows,split):
    if [tuple(row["args"]) for row in rows]!=jobs(split):
        raise ValueError("incomplete or reordered cohort")
    report = {}
    for shape in f.s.SHAPES:
        for mass in MASSES:
            checks = [verify(row) for row in rows if row["args"][0]==shape and row["args"][-1]==mass]
            group = [x for x in checks if x is not None]
            stopped = [x for x in group if x["stop"]]
            result = dict(n=len(checks),reject=len(checks)-len(group))
            for key in ("failed","stop","miss","false_stop","unsafe_exit","base_success","guard_success",
                        "lost","base_collision","guard_collision","new_collision"):
                result[key] = sum(x[key] for x in group)
            for k in ("base_peak","guard_peak"):
                result[k] = max((x[k] for x in group),default=None)
            if stopped:
                result["min_gap_mm"] = min(x["gap_mm"] for x in stopped)
                for k in ("saved_ms","base_xy","guard_xy"):
                    result["mean_"+k] = float(np.mean([x[k] for x in stopped]))
            report[f"{shape}_{mass}"] = result
    return report


def worker(args):
    return simulate(*args)


def main(description,jobs,worker,summarize):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--split",choices=SIZES,required=True)
    parser.add_argument("--out",type=Path,required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--read",type=Path)
    group.add_argument("--collect",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.collect:
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(worker,jobs(args.split)))
        blob = json.dumps(rows,allow_nan=False,sort_keys=True,separators=(",",":")).encode()
        (args.out/"runs.json.gz").write_bytes(gzip.compress(blob,mtime=0))
    else:
        rows = json.loads(gzip.decompress((args.read/"runs.json.gz").read_bytes()))
    f.live.m.write(args.out/"summary.json",summarize(rows,args.split))


if __name__=="__main__":
    main(__doc__,jobs,worker,summarize)
