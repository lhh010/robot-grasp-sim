"""Prospective comparison of stock, 2 mm and half-amplitude load relief."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import load_relief as base

f,g,c,v = base.f,base.g,base.c,base.v
SIZES = {"dev": ((36,33),(53,54)), "holdout": ((34,31),(40,38),(45,47),(49,50),(56,58))}
SEEDS = {"dev": range(6321000,6321004), "holdout": range(6320100,6320124)}
MASSES = (135,145)
MODES = ("stock","full","half")
HISTORY = (("holdout","box",55,57,6310109,145),("holdout","box",35,32,6310106,135))


class Trial(base.Trial):
    def measure_grip(self,obs,paths,mode):
        self.half = mode=="half"
        self.denied = None
        self.motion = None
        result = super().measure_grip(obs,paths,"stock" if mode=="stock" else "relief")
        result.update(motion=self.motion,denied=self.denied)
        return result

    def choose(self,n,q,qd):
        target,speed = super().choose(n,q,qd)
        cmd = self.relief["command"]
        if not self.half or not cmd or cmd["step"]!=n:
            return target,speed
        path = self.offset_path
        half = path[0]+.5*(path-path[0])
        reason,_ = g.preflight(self,half,float(self.arm.opening()))
        if reason:
            self.denied = reason
            self.offset_path = None
            self.relief["command"] = None
            return g.Trial.choose(self,n,q,qd)
        self.offset_path = half
        velocity = (half[1]-half[0])/g.DT
        cmd["actual"] = (half[1]+self.arm.lead*velocity).tolist()
        return half[1],velocity

    def contact_sample(self,phase):
        sample = super().contact_sample(phase)
        if self.relief["candidate"] is not None:
            if self.motion is None:
                self.motion = dict(xy_mm=0.,rise_mm=0.,samples=0)
            xyz = self.d.joint("cube_free").qpos[:3]
            delta = 1000*(xyz-self.start_xyz)
            self.motion["xy_mm"] = max(self.motion["xy_mm"],float(np.linalg.norm(delta[:2])))
            self.motion["rise_mm"] = max(self.motion["rise_mm"],float(delta[2]))
            self.motion["samples"] += 1
        return sample


def simulate(args):
    split,shape,w,h,seed,mass=args
    item=f.vision.Fixture("stop_0",shape,(w,w,h));key="90g_mu1.0"
    model,data=f.live.begin(item,key)
    body=model.geom_bodyid[model.geom("shape").id]
    model.body_inertia[body]*=mass/90;model.body_mass[body]=mass/1000;mj.mj_setConst(model,data)
    with mj.Renderer(model,height=f.vision.PIXELS,width=f.vision.PIXELS) as rr:
        obs,exposures,_=f.live.observe(item,seed,0,"clean",model,data,rr)
    frames,_=f.a.frames_of(obs,exposures,"clean",0)
    _,old=f.a.observe_plan(frames)
    plan,reason=f.fresh(old,frames[old["frame"]])
    if reason!="complete" or plan["frame"]!=0:
        return dict(args=list(args),status="clean_observation_reject",path=None,
                    depth=f.a.sha(frames[old["frame"]]),model=f.s.DIGEST,rule=g.RULE,runs=[],
                    observation_reject=dict(reason=reason,frame=old["frame"]))
    obs.update(candidate=plan["candidate"],observation=f.vision.propose(plan["image"]),depth_sha256=f.a.sha(plan["image"]))
    trial=Trial("so101",item)
    trial.models=f.s.frozen();trial.args=tuple(args[1:]);trial.scene_args=args;trial.rule=g.RULE;trial.loss_channel="mixed"
    arm=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=MODES)
    runs=arm["values"].get(key,[])
    for r in runs:
        n=(r["first"] or {}).get("step")
        checkpoints=sorted({g.l.N}|({n} if n else set()))
        r["prefixes"]={str(k):r["prefixes"][k-1] for k in checkpoints}
    return dict(args=list(args),status=arm["status"],path=arm.get("path_hash"),depth=obs["depth_sha256"],
                model=f.s.DIGEST,rule=g.RULE,runs=runs)

def jobs(split):
    return [(split,shape,w,h,seed,mass) for shape in c.ARMS for w,h in SIZES[split] for seed in SEEDS[split] for mass in MASSES]
def shard(task):
    split,shape,i,j,out=task
    w,h=SIZES[split][i]
    rows=[simulate((split,shape,w,h,seed,mass)) for seed in SEEDS[split][j:j+2] for mass in MASSES]
    for row in rows:verify(row)
    p=out/shape/f"{i}-{j:02}.json.xz";tmp=p.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(c.canonical(rows),preset=4));tmp.replace(p)
    print(split,shape,i,j,"complete",flush=True)
def load(out,split):
    rows=[r for shape in c.ARMS for p in sorted((out/shape).glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    keys=[tuple(r["args"]) for r in rows]
    assert len(keys)==len(set(keys))==len(jobs(split)) and set(keys)==set(jobs(split))
    for r in rows:verify(r)
    return rows
def collect(split,out,workers):
    tasks=[]
    for shape in c.ARMS:
        (out/shape).mkdir(parents=True,exist_ok=True)
        for i in range(len(SIZES[split])):
            for j in range(0,len(SEEDS[split]),2):
                p=out/shape/f"{i}-{j:02}.json.xz"
                if p.exists():
                    rows=json.loads(lzma.decompress(p.read_bytes()));assert len(rows)==2*len(MASSES)
                    for r in rows:verify(r)
                    continue
                tasks.append((split,shape,i,j,out))
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:list(pool.map(shard,tasks))

def original(x):
    return {k:value for k,value in x.items() if k not in ("motion","denied")}


def verify(row):
    if row["status"]!="admitted":
        base.verify(row)
        return
    stock,full,half = row["runs"]
    base.verify(dict(row,runs=[stock,full]))
    if half["denied"] is not None:
        if not full["relief"]["command"] or dict(half,denied=None)!=stock:
            raise ValueError("rejected path diverged from stock")
    else:
        base.verify(dict(row,runs=[stock,half]))
    if half["relief"]["command"]:
        a,b = (x["relief"]["command"] for x in (full,half))
        if a["original"]!=b["original"]:
            raise ValueError("different hold command")
        target = (np.asarray(a["original"])+a["actual"])/2
        if not np.allclose(target,b["actual"],atol=1e-12,rtol=0):
            raise ValueError("not a half step")
    for x in row["runs"]:
        z = x["relief"]
        if z["candidate"]:
            m = x["motion"]
            if (m["samples"]!=x["steps"]-z["candidate"]["step"]+1 or
                    m["xy_mm"]<z["max_xy_mm"] or m["rise_mm"]<z["max_rise_mm"]):
                raise ValueError("incomplete motion record")


def historical():
    rows = []
    for args in HISTORY:
        row = simulate(args)
        verify(row)
        ref = base.simulate(args)
        if [original(x) for x in row["runs"][:2]]!=ref["runs"]:
            raise ValueError("changed stock or full-amplitude trajectory")
        rows.append(row)
    return rows


def summarize(rows):
    details = []
    for row in rows:
        verify(row)
        if not row["runs"] or not row["runs"][0]["relief"]["candidate"]:
            continue
        outcomes = {}
        for name,x in zip(MODES,row["runs"]):
            z = x["relief"]
            outcomes[name] = dict(safe=v.safe(x),released=x["released"],peak_N=x["peak"],
                collision=x["collision"],motion=x["motion"],denied=x["denied"],
                gap_mm=1000*x["gap"],tcp_mm=z["tcp_delta_mm"],desk_N=z["end_desk_N"],
                release_xy_mm=z["max_xy_mm"],release_rise_mm=z["max_rise_mm"])
        details.append(dict(args=row["args"],outcomes=outcomes))
    reports = {}
    for j,name in enumerate(MODES[1:],1):
        pairs = []
        for row in rows:
            runs = row["runs"]
            if not runs:
                pairs.append(row)
                continue
            a,b = runs[0],runs[j]
            if b["denied"] is not None:
                a = dict(a,relief=dict(a["relief"],status="half_rejected"))
                b = a
            pairs.append(dict(row,runs=[a,b]))
        report = base.summarize(pairs)
        groups = report["groups"]
        blocks = [x for k,x in groups.items() if k.startswith("seed_")]
        ix = np.random.default_rng(632).integers(len(blocks),size=(10000,len(blocks)))
        diff = np.array([x["safe_gain"]-x["safe_loss"] for x in blocks])
        groups["all"]["whole_motion_over_2mm"] = sum(
            max(x["outcomes"][name]["motion"][k] for k in ("rise_mm","xy_mm"))>2 for x in details)
        groups["all"]["half_denied"] = sum(x["outcomes"][name]["denied"] is not None for x in details)
        reports[name] = dict(groups=groups,safe_count_delta95=np.quantile(diff[ix].sum(1),[.025,.975]).tolist())
    return dict(reports=reports,details=details,actual=sum(len(row["runs"]) for row in rows))

if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SIZES,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.read is None:
        collect(args.split,args.out,args.workers)
    rows = load(args.read or args.out,args.split)
    f.live.m.write(args.out/"summary.json",summarize(rows))
