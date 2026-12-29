"""Fresh conditional counterfactual of release-target hold versus normal retreat."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import guarded_withdrawal as g

v,c,f,l = g.v,g.c,g.f,g.l
SIZES={"dev":((42,44),(54,53)),"holdout":((36,35),(43,44),(47,49),(54,55),(59,57))}
SEEDS={"dev":range(8351000,8351004),"holdout":range(8350100,8350111+1)}
MASSES=g.MASSES
MODES=("reference","hold")
DT=.002
HORIZON=460
COLS=("step","phase","solve_time","after_time","tool_solve_xyz","tool_solve_quat",
      "object_solve_xyz","object_solve_quat","tool_after_xyz","tool_after_quat",
      "object_after_xyz","object_after_quat","slider_before","slider_after",
      "slider_vel_before","slider_vel_after","jaw_command","arm_command",
      "gap_solve","gap_after","normal","desk","bad","contact_pairs")
I={k:i for i,k in enumerate(COLS)}


class Observer(g.Trial):
    def measure_grip(self,obs,paths,mode):
        self.hold_target=mode=="hold"
        self.motion=[]
        self.cutoff=None
        self.motion_sample=None
        r=super().measure_grip(obs,paths,"withdraw")
        r["motion"]=dict(columns=COLS,samples=self.motion,prefix=self.cutoff)
        return r

    def execute(self,paths):
        seq=dict(paths)
        if self.hold_target:
            seq["retreat"]=np.tile(seq["release"][-1],(len(seq["retreat"]),1))
        self.release_steps=len(seq["release"])-1
        self.release_count=0
        d,m,arm=self.d,self.m,self.arm
        scratch=mj.MjData(m)
        geoms=[i for i in self.finger_geoms if f.p.pick.pre.pair_mask(m,i,self.object_geom)]
        def gap(data):
            return float(min(mj.mj_geomDistance(m,data,i,self.object_geom,.1,None) for i in geoms))
        def pose(data):
            return [g.tcp(arm,data).tolist(),data.xquat[arm.hand].tolist(),
                    data.xpos[self.body].tolist(),data.xquat[self.body].tolist()]
        original=arm.step
        def capture(q,qd,effort):
            phase=self.phase
            if phase=="release":self.release_count+=1
            self.motion_sample=None
            # Only the actual last release sample and retreat need this expensive observer.
            active=phase=="retreat" or (phase=="release" and self.release_count==self.release_steps)
            if not active:
                original(q,qd,effort)
                return
            t=float(d.time);before=d.qpos[arm.jaws].tolist();vel=d.qvel[self.dofs].tolist()
            original(q,qd,effort)
            after=float(d.time)
            assert abs(after-t-DT)<1e-10
            # MuJoCo caches kinematics/constraints from solve input, whilst qpos has advanced.
            pre=pose(d);gap0=gap(d)
            scratch.qpos[:]=d.qpos
            mj.mj_kinematics(m,scratch)
            post=pose(scratch);gap1=gap(scratch)
            self.motion_sample=[self.steps+1,phase,t,after,*pre,*post,before,d.qpos[arm.jaws].tolist(),
                vel,d.qvel[self.dofs].tolist(),d.ctrl[arm.n:].tolist(),d.ctrl[:arm.n].tolist(),gap0,gap1]
        arm.step=capture
        try:return super().execute(list(seq.items()))
        finally:arm.step=original

    def contact_sample(self,phase):
        force,desk,bad=super().contact_sample(phase)
        if self.motion_sample is not None:
            x=self.motion_sample
            assert x[0]==self.steps and x[1]==phase
            pairs=[list(map(int,z.geom)) for z in self.d.contact if z.efc_address>=0 and
                   self.object_geom in z.geom and any(int(k) in self.finger_geoms for k in z.geom)]
            x.extend([force.tolist(),float(desk),bad,pairs])
            self.motion.append(x)
            if phase=="release":
                self.cutoff=dict(trajectory=self.withdraw_prefix.hexdigest(),
                    state=f.p.pick.support.state_digest(self.d.qpos,self.d.qvel,self.d.ctrl),
                    step=self.steps)
        return force,desk,bad


def eligible(r):
    return not r["released"] and r["intervention"]["abort"] is None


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


def vals(samples,key):
    return [x[I[key]] for x in samples]


def ok(samples,coherent=False):
    return [f.p.pick.separated(x[I["gap_solve" if coherent else "gap_after"]],sum(x[I["normal"]])) for x in samples]


def timing(flags,offset_ms=0):
    return dict(first_ms=2*flags.index(True)+offset_ms if any(flags) else None,
                sustained_ms=2*max((i+1 for i,b in enumerate(flags) if not b),default=0)+offset_ms if flags[-1] else None,
                recontact=any(a and not b for a,b in zip(flags,flags[1:])))


def movement(samples,indices,when="after"):
    xyz=np.asarray(vals(samples,"object_"+when+"_xyz"))
    tool=np.asarray(vals(samples,"tool_"+when+"_xyz"))
    q=np.asarray(vals(samples,"object_"+when+"_quat"))
    # In both timelines use the actual integrated state at the score cutoff as origin.
    delta=(xyz-np.asarray(samples[0][I["object_after_xyz"]]))*1000
    tool_delta=(tool-np.asarray(samples[0][I["tool_after_xyz"]]))*1000
    q0=np.asarray(samples[0][I["object_after_quat"]])
    turn=2*np.degrees(np.arccos(np.clip(np.abs(q@q0),0,1)))
    indices=np.array(indices,dtype=int)
    if not len(indices):return None
    return dict(xy_mm=float(np.max(np.linalg.norm(delta[indices,:2],axis=1))),
                rise_mm=float(max(0,np.max(delta[indices,2]))),
                rotation_deg=float(np.max(turn[indices])),tool_motion_mm=float(np.max(np.linalg.norm(tool_delta[indices],axis=1))),
                relative_motion_mm=float(np.max(np.linalg.norm((tool_delta-delta)[indices],axis=1))),
                min_desk_N=float(min(samples[i][I["desk"]] for i in indices)),
                unsupported_steps=sum(samples[i][I["desk"]]<=.1 for i in indices))


def audit(run):
    s=run["motion"]["samples"];flags=ok(s);coherent=ok(s,True);t=timing(flags)
    last=HORIZON if t["sustained_ms"] is None else t["sustained_ms"]//2
    # Include last sample through sustained separation; also only force-bearing contact solves.
    contact=[i for i,x in enumerate(s) if sum(x[I["normal"]])>=.01]
    p=run["motion"]["prefix"]
    assert len(s)==HORIZON+1 and [x[0] for x in s]==list(range(p["step"],p["step"]+HORIZON+1))
    assert s[0][1]=="release" and all(x[1]=="retreat" for x in s[1:])
    assert all(len(x)==len(COLS) and abs(x[3]-x[2]-DT)<1e-10 for x in s)
    assert all(abs(a[3]-b[2])<1e-10 for a,b in zip(s,s[1:]))
    assert flags[0]==run["released"] and s[-1][I["gap_after"]]==run["gap"]
    assert p["step"]==run["telemetry"]["phase_end"]["release"] and s[-1][0]==run["steps"]
    assert not run["released"] and run["intervention"]["abort"] is None
    assert all(np.isfinite(x[I["object_after_xyz"]]).all() for x in s)
    return dict(**t,coherent=timing(coherent,-2),whole=movement(s,range(len(s))),
                through_separation=movement(s,range(last+1)),while_normal_contact=movement(s,contact),
                coherent_contact_motion=movement(s,[i for i in contact if i],"solve"),
                collision=run["collision"],collision_before_retreat=any(x["phase"]!="retreat" for x in run["contacts_bad"]),
                retreat_bad_steps=sum(bool(x[I["bad"]]) for x in s[1:]),
                first_retreat_bad_ms=next((2*i for i,x in enumerate(s) if i and x[I["bad"]]),None),
                cutoff_open_mm=1000*sum(s[0][I["slider_after"]]),terminal_open_mm=1000*sum(s[-1][I["slider_after"]]),
                max_jaw_normal_N=max(sum(x[I["normal"]]) for x in s),
                terminal_gap_mm=1000*run["gap"],stop=run["stop"],
                actual_target_changed=any(x[I["arm_command"]]!=s[1][I["arm_command"]] for x in s[2:]))


def verify(row):
    assert row["model"]==f.s.DIGEST and row["rule"]==g.RULE
    runs=row["runs"]
    if row["status"]!="admitted":
        assert not runs
        return
    base=runs[0]
    assert bool(base["contacts_bad"])==base["collision"]
    assert len(runs)==(3 if eligible(base) else 1)
    if len(runs)==1:return
    a,b=runs[1:]
    assert c.canonical(base)==c.canonical({k:x for k,x in a.items() if k!="motion"}),"observer changed physical trajectory"
    assert a["motion"]["prefix"]==b["motion"]["prefix"] and a["motion"]["samples"][0]==b["motion"]["samples"][0]
    assert a["released"]==b["released"] and a["stop"]==b["stop"]
    assert not audit(b)["actual_target_changed"],"hold target changed"
    for x in (a,b):
        assert list(x["motion"]["columns"])==list(COLS)
        audit(x)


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


def summarize(rows):
    counts=Counter();pairs=[]
    for row in rows:
        verify(row);runs=row["runs"]
        if not runs:
            counts["reject"]+=1;counts[row["status"]]+=1;continue
        a=runs[0]
        for k,b in dict(strict=a["success"],collision=a["collision"],high=a["peak"]>2,
                        release_failure=not a["released"],abort=a["intervention"]["abort"] is not None,
                        safe=v.safe(a),eligible=eligible(a)).items():counts[k]+=int(b)
        if len(runs)==3:
            pairs.append(dict(args=row["args"],pair=dict(zip(MODES,map(audit,runs[1:])))))
    groups={}
    for name,subset in (("all",pairs),("no_prior_collision",[x for x in pairs if not x["pair"]["reference"]["collision_before_retreat"]]),
                        ("prior_collision",[x for x in pairs if x["pair"]["reference"]["collision_before_retreat"]])):
        names={}
        for mode in MODES:
            a=[x["pair"][mode] for x in subset]
            def stats(x):return dict(n=len(x),min=min(x,default=None),median=float(np.median(x)) if x else None,max=max(x,default=None))
            names[mode]=dict(n=len(a),sustained=sum(x["sustained_ms"] is not None for x in a),
                sustained_ms=stats([x["sustained_ms"] for x in a if x["sustained_ms"] is not None]),
                coherent_sustained=sum(x["coherent"]["sustained_ms"] is not None for x in a),
                collision=sum(x["collision"] for x in a),retreat_bad=sum(x["retreat_bad_steps"]>0 for x in a),
                whole={k:stats([x["whole"][k] for x in a]) for k in ("xy_mm","rise_mm","rotation_deg","tool_motion_mm","unsupported_steps")},
                before_separation={k:stats([x["through_separation"][k] for x in a]) for k in ("xy_mm","rise_mm","rotation_deg","tool_motion_mm","unsupported_steps")},
                contact_motion={k:stats([x["coherent_contact_motion"][k] for x in a if x["coherent_contact_motion"]]) for k in ("xy_mm","rise_mm","rotation_deg","tool_motion_mm","unsupported_steps")})
        groups[name]=names
    return dict(n=len(rows),actual=sum(len(r["runs"]) for r in rows),counts=dict(counts),groups=groups,pairs=pairs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SIZES,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--read",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not a.read:collect(a.split,a.out,a.workers)
    f.live.m.write(a.out/"summary.json",summarize(load(a.read or a.out,a.split)))


if __name__=="__main__":main()
