"""Paired observer for the last placement solve, before opening the jaws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import normal_release_motion as n
from robot_grasp.so101 import jaw_constraint_audit as jaw
from robot_grasp.so101.micro_unload import force_eval

g,c,f,l = n.g,n.c,n.f,n.l
SIZES = {"dev":((37,36),(51,49)), "holdout":((34,33),(41,42),(46,45),(52,53),(56,55))}
SEEDS = {"dev":range(8361000,8361004), "holdout":range(8360100,8360112)}
MASSES = (135,145)
MODES = ("reference",)


def preload(x,mass):
    return bool(x["downward_N"]>1 and x["desk_z_N"]>mass*.00981+1)


class Observer(n.Observer):
    def measure_grip(self,obs,paths,mode):
        self.series = []
        self.lookup = {k:len(path)-1 for k,path in paths}
        self.last_phase = None
        r = super().measure_grip(obs,paths,mode)
        r["series"] = self.series
        return r

    def contact_sample(self,phase):
        forces,desk,bad = super().contact_sample(phase)
        if phase not in ("place","release"):
            return forces,desk,bad
        if phase!=self.last_phase:
            self.last_phase = phase
            self.index = 0
        self.index += 1
        if (self.index-1)%10 and self.index!=self.lookup[phase]:
            return forces,desk,bad
        arm,m,d = self.arm,self.m,self.d
        joints = m.body_jntadr[arm.fingers]
        dofs = m.jnt_dofadr[joints]
        # Cached kinematics are solve-input values. The slide inputs are
        # recorded immediately before integration by execute().
        raw = jaw.forces(m,d,dofs,self.finger_geoms,self.object_geom,self.desk)
        raw.update(step=self.steps,solve_time=float(d.time-m.opt.timestep),state_after_time=float(d.time),
            axes_world=d.xaxis[joints].tolist(),pos_before_m=self.before,
            pos_after_m=d.qpos[arm.jaws].tolist(),ctrl=d.ctrl[arm.n:].tolist())
        self.series.append(dict(**force_eval(raw),phase=phase,index=self.index,
            normal_N=forces.tolist(),tool=g.tcp(arm,d).tolist(),object_xyz=d.xpos[self.body].tolist(),
            constraint_N=d.qfrc_constraint[dofs].tolist(),error=raw["reconciliation_max"]))
        return forces,desk,bad

    def execute(self,paths):
        step = self.arm.step
        def capture(q,qd,effort):
            self.before = self.d.qpos[self.arm.jaws].tolist()
            step(q,qd,effort)
        self.arm.step = capture
        try:
            return super().execute(paths)
        finally:
            self.arm.step = step


def eligible(r):
    return not r["stop"] and r["intervention"]["abort"] is None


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
    info=dict(args=list(args),model=f.s.DIGEST,rule=g.RULE,runs=[])
    if reason!="complete" or plan["frame"]!=0:
        return dict(info,status="clean_observation_reject",path=None,depth=f.a.sha(frames[old["frame"]]),
                    observation_reject=dict(reason=reason,frame=old["frame"]))
    obs.update(candidate=plan["candidate"],observation=f.vision.propose(plan["image"]),depth_sha256=f.a.sha(plan["image"]))
    def run(typ,modes):
        trial=typ("so101",item)
        trial.models=f.s.frozen();trial.args=tuple(args[1:]);trial.scene_args=args;trial.rule=g.RULE;trial.loss_channel="mixed"
        result=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=modes)
        runs=result["values"].get(key,[])
        for r in runs:
            n=(r["first"] or {}).get("step")
            checkpoints=sorted({l.N}|({n} if n else set()))
            r["prefixes"]={str(k):r["prefixes"][k-1] for k in checkpoints}
        return result,runs
    a,runs=run(g.Trial,("withdraw",))
    if runs and eligible(runs[0]):
        b,pair=run(Observer,MODES)
        assert a["status"]==b["status"] and a["path_hash"]==b["path_hash"]
        runs+=pair
    return dict(info,status=a["status"],path=a.get("path_hash"),depth=obs["depth_sha256"],runs=runs)


def verify(row):
    if row["model"]!=f.s.DIGEST or row["rule"]!=g.RULE:
        raise ValueError("unexpected model")
    runs = row["runs"]
    if row["status"]!="admitted":
        if runs:
            raise ValueError("executed despite rejection")
        return
    if len(runs)!=1+int(eligible(runs[0])) or not row["path"]:
        raise ValueError("missing observation")
    if not eligible(runs[0]):
        return
    a,b = runs
    if a!={k:x for k,x in b.items() if k not in ("series","motion")}:
        raise ValueError("observer changed trajectory")
    ends = a["telemetry"]["phase_end"]
    seq = b["series"]
    expected = []
    for phase,prev in (("place","carry"),("release","place")):
        length = ends[phase]-ends[prev]
        expected.extend((phase,j,ends[prev]+j) for j in sorted(set(range(1,length+1,10))|{length}))
    if [(x["phase"],x["index"],x["step"]) for x in seq]!=expected:
        raise ValueError("wrong phase alignment")
    for x in seq:
        if (not 0<=x["error"]<=jaw.TOL or abs(x["solve_time"]-(x["step"]-1)*n.DT)>1e-9
                or abs(x["state_after_time"]-x["solve_time"]-n.DT)>1e-10):
            raise ValueError("wrong solve time or force attribution")
    cutoff = b["motion"]["samples"]
    if len(cutoff)!=461 or n.ok(cutoff)[0]!=b["released"]:
        raise ValueError("incorrect release verdict")
    if seq[-1]["normal_N"]!=cutoff[0][n.I["normal"]]:
        raise ValueError("inconsistent final load")


def measure(row):
    r = row["runs"][1]
    series = r["series"]
    place = [x for x in series if x["phase"]=="place"]
    release = [x for x in series if x["phase"]=="release"]
    last = place[-1]
    m = row["args"][-1]
    samples = r["motion"]["samples"]
    xyz = np.asarray(n.vals(samples,"object_solve_xyz"))
    force = np.asarray(n.vals(samples,"normal")).sum(1)
    contact = np.where(force[1:]>=.01)[0]+1
    start = np.asarray(samples[0][n.I["object_after_xyz"]])
    drag = 0. if not len(contact) else float(max(np.linalg.norm(xyz[contact,:2]-start[:2],axis=1))*1000)
    first = next((x for x in place if preload(x,m)),None)
    return dict(args=row["args"],released=r["released"],success=r["success"],collision=r["collision"],
        high=r["peak"]>2,preload=preload(last,m),preload_lead_ms=2*(release[0]["step"]-first["step"]) if first else None,
        downward_N=last["downward_N"],desk_N=last["desk_z_N"],normal_N=sum(last["normal_N"]),
        opening_mm=1000*last["opening_before_m"],tool_z_mm=1000*last["tool"][2],
        tangent_N=last["tangent_resist_N"],release_tangent_N=release[-1]["tangent_resist_N"],
        release_open_mm=1000*release[-1]["opening_after_m"],drag_mm=drag)


def compare(cases):
    result = {}
    for released in (False,True):
        group = [x for x in cases if x["released"]==released]
        stats = dict(n=len(group),preload=sum(x["preload"] for x in group),
                     drag_over_2=sum(x["drag_mm"]>2 for x in group))
        for k in ("desk_N","downward_N","normal_N","opening_mm","tangent_N","release_tangent_N","drag_mm"):
            stats[k] = float(np.median([x[k] for x in group])) if group else None
        result["released" if released else "failed"] = stats
    return result


def summarize(rows):
    cases = [measure(x) for x in rows if len(x["runs"])==2]
    all_runs = [x["runs"][0] for x in rows if x["runs"]]
    seeds = sorted({x["args"][4] for x in rows})
    ix = np.random.default_rng(836).integers(len(seeds),size=(10000,len(seeds)))
    rates = []
    for released in (False,True):
        groups = [[x for x in cases if x["args"][4]==k and x["released"]==released] for k in seeds]
        total = np.array([len(x) for x in groups])[ix].sum(1)
        hits = np.array([sum(y["preload"] for y in x) for x in groups])[ix].sum(1)
        rates.append(np.divide(hits,total,out=np.full(len(ix),np.nan),where=total>0))
    delta = rates[0]-rates[1]
    valid = delta[np.isfinite(delta)]
    return dict(n=len(rows),actual=sum(len(x["runs"]) for x in rows),reject=len(rows)-len(all_runs),
        early=sum(x["stop"] for x in all_runs),abort=sum(x["intervention"]["abort"] is not None for x in all_runs),
        strict=sum(x["success"] for x in all_runs),collision=sum(x["collision"] for x in all_runs),
        high=sum(x["peak"]>2 for x in all_runs),failed_release=sum(not x["released"] for x in all_runs),
        groups=compare(cases),valid_bootstrap=len(valid),
        interval=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,
        strata={f"{s}_{m}":compare([x for x in cases if x["args"][1]==s and x["args"][-1]==m])
                for s in c.ARMS for m in MASSES},cases=cases)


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
                if not p.exists():tasks.append((split,shape,i,j,out))
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:list(pool.map(shard,tasks))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SIZES,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--read",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not a.read:collect(a.split,a.out,a.workers)
    f.live.m.write(a.out/"summary.json",summarize(load(a.read or a.out,a.split)))


if __name__=="__main__":main()
