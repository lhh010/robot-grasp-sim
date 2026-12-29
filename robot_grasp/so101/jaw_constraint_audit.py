"""Observe signed generalized jaw forces without changing alpha.15 control."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np
from robot_grasp.so101 import guarded_withdrawal as g

v,c,f,l=g.v,g.c,g.f,g.l
SIZES={"dev":((40,42),(52,51)),"holdout":((39,37),(43,46),(48,49),(54,56),(57,58))}
SEEDS={"dev":range(6301000,6301004),"holdout":range(6300100,6300112)}
MASSES=g.MASSES
MODES=("control","observe")
HISTORICAL=(("dev","cylinder",50,49,6291000,145),("holdout","box",58,59,6290103,145),
            ("holdout","cylinder",38,36,6290103,145))
CONTACT_TYPES={int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS),
               int(mj.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL),
               int(mj.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)}
GROUPS=("jaw_object","jaw_jaw","jaw_desk","object_desk","other_contact","joint_limit","other_constraint")
TOL=1e-8

def project(m,d,values):
    x=np.zeros(m.nv,dtype=np.float64)
    if d.nefc: mj.mj_mulJacTVec(m,d,x,np.ascontiguousarray(values,dtype=np.float64))
    return x

def contact_group(a,b,jaws,obj,desk):
    pair={a,b}
    if a in jaws and b in jaws: return "jaw_jaw"
    if (a in jaws or b in jaws) and obj in pair: return "jaw_object"
    if (a in jaws or b in jaws) and desk in pair: return "jaw_desk"
    if pair=={obj,desk}: return "object_desk"
    return "other_contact"

def forces(m,d,dofs,jaws,obj,desk):
    n=d.nefc
    ty=np.asarray(d.efc_type[:n]); ids=np.asarray(d.efc_id[:n])
    ef=np.asarray(d.efc_force[:n])
    contact=np.isin(ty,list(CONTACT_TYPES))
    groups={k:np.zeros(m.nv) for k in GROUPS}
    details=[]
    seen=np.zeros(n,dtype=bool)
    for j in np.unique(ids[contact]):
        j=int(j);rows=contact&(ids==j);seen|=rows
        x=d.contact[j];a,b=map(int,x.geom)
        assert x.efc_address>=0
        group=contact_group(a,b,jaws,obj,desk)
        z=project(m,d,np.where(rows,ef,0.))
        groups[group]+=z
        # Only these contact classes can directly affect identified jaw/object support.
        if group!="other_contact":
            wrench=np.zeros(6);mj.mj_contactForce(m,d,j,wrench)
            details.append(dict(group=group,geoms=[a,b],bodies=[m.body(int(m.geom_bodyid[k])).name for k in (a,b)],
                rows=int(rows.sum()),position_m=x.pos.tolist(),frame=x.frame.reshape(3,3).tolist(),
                wrench_local=wrench.tolist(),dist_m=float(x.dist),jaw_N=z[dofs].tolist()))
    assert np.array_equal(seen,contact)
    joint=(ty==int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT))&~contact
    groups["joint_limit"]=project(m,d,np.where(joint,ef,0.))
    groups["other_constraint"]=project(m,d,np.where(~contact&~joint,ef,0.))
    total=sum(groups.values())
    err=float(np.max(np.abs(total-d.qfrc_constraint)))
    expected=project(m,d,ef)
    fullerr=float(np.max(np.abs(expected-d.qfrc_constraint)))
    if err>TOL or fullerr>TOL:
        raise ValueError(f"constraint projection mismatch: {err}, {fullerr}")
    return dict(groups_N={k:z[dofs].tolist() for k,z in groups.items()},contacts=details,
                reconciliation_max=err,full_projection_max=fullerr,n_rows=int(n))

class Trial(g.Trial):
    def measure_grip(self,obs,paths,mode):
        self.observe_force=mode=="observe"
        self.audit=dict(samples=[],release=None,terminal=None,integrator=None,dt=None)
        self.phase_counts=Counter()
        self.phase_lengths={k:len(p)-1 for k,p in paths}
        self.current_sample=None
        r=super().measure_grip(obs,paths,"withdraw")
        if self.observe_force:
            r["constraint_audit"]=self.audit
        return r

    def execute(self,paths):
        if not self.observe_force: return super().execute(paths)
        arm=self.arm;d=self.d;m=self.m
        joints=m.body_jntadr[arm.fingers]
        dofs=m.jnt_dofadr[joints]
        assert np.array_equal(m.jnt_qposadr[joints],arm.jaws)
        assert all(m.jnt_type[j]==mj.mjtJoint.mjJNT_SLIDE for j in joints)
        assert tuple(arm.arm.signs)==(1,1)
        assert m.opt.integrator==mj.mjtIntegrator.mjINT_IMPLICITFAST
        assert abs(m.opt.timestep-.002)<1e-12
        self.audit.update(integrator="implicitfast",dt=float(m.opt.timestep),joints=[m.joint(int(j)).name for j in joints],
                          damping=m.dof_damping[dofs].tolist(),dofs=dofs.tolist())
        original=arm.step
        def capture(q,qd,effort):
            phase=self.phase;n=self.steps+1
            self.phase_counts[phase]+=1
            i=self.phase_counts[phase]
            active=phase in ("release","retreat") or self.abort is not None
            sample=active and (i==1 or (n-1)%10==0 or i==self.phase_lengths[phase] or
                               (self.abort is not None and n==self.abort["step"]+1))
            self.current_sample=None
            if not sample:
                original(q,qd,effort)
                return
            # These positions/velocities are from the input state. No forward pass.
            time0=float(d.time);pos0=d.qpos[arm.jaws].copy();vel0=d.qvel[dofs].copy()
            original(q,qd,effort)
            time1=float(d.time)
            if abs(time1-time0-m.opt.timestep)>1e-10: raise ValueError("step time incoherent")
            # The original solve caches constraint rows, force/geometry, qacc at time0.
            # qpos/qvel/time have already advanced to time1 under implicitfast.
            z=dict(step=n,phase=phase,phase_step=i,solve_time=time0,state_after_time=time1,
                   pos_before_m=pos0.tolist(),vel_before_m_s=vel0.tolist(),
                   pos_after_m=d.qpos[arm.jaws].tolist(),vel_after_m_s=d.qvel[dofs].tolist(),
                   axes_world=d.xaxis[joints].tolist(),ctrl=d.ctrl[arm.n:].tolist(),
                   actuator_N=d.qfrc_actuator[dofs].tolist(),constraint_N=d.qfrc_constraint[dofs].tolist(),
                   passive_N=d.qfrc_passive[dofs].tolist(),bias_N=d.qfrc_bias[dofs].tolist(),
                   smooth_N=d.qfrc_smooth[dofs].tolist(),applied_N=d.qfrc_applied[dofs].tolist(),
                   qacc_m_s2=d.qacc[dofs].tolist(),
                   object_xyz_at_solve_m=d.xpos[self.body].tolist())
            z.update(forces(m,d,dofs,self.finger_geoms,self.object_geom,self.desk))
            self.audit["samples"].append(z);self.current_sample=z
        arm.step=capture
        try: return super().execute(paths)
        finally: arm.step=original

    def contact_sample(self,phase):
        force,desk,bad=super().contact_sample(phase)
        if self.observe_force and self.current_sample is not None:
            z=self.current_sample
            assert z["step"]==self.steps and z["phase"]==phase
            z.update(normal_N=force.tolist(),desk_N=float(desk),bad_contact=bool(bad))
            if phase in ("release","retreat") and z["phase_step"]==self.phase_lengths[phase]:
                info=dict(sample_step=self.steps,separation_after_m=self.separation(),normal_sum_N=float(sum(force)),
                          opening_after_m=float(self.arm.opening()))
                self.audit["release" if phase=="release" else "terminal"]=info
        return force,desk,bad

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
        checkpoints=sorted({l.N}|({n} if n else set()))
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
                    rows=json.loads(lzma.decompress(p.read_bytes()));assert len(rows)==12
                    for r in rows:verify(r)
                    continue
                tasks.append((split,shape,i,j,out))
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:list(pool.map(shard,tasks))

def verify(row):
    if row["status"]!="admitted":
        assert not row["runs"]
        if row["status"]=="clean_observation_reject":
            p=row["observation_reject"];assert p["reason"]!="complete" or p["frame"]!=0
        return
    assert len(row["runs"])==2 and row["path"] and row["model"]==f.s.DIGEST
    a,b=row["runs"];z=b["constraint_audit"]
    assert c.canonical(a)==c.canonical({k:x for k,x in b.items() if k!="constraint_audit"}),"observer changed physics"
    i=b["intervention"];alarm=i["alarm"].copy()
    if alarm["first"]:alarm["first"]={k:x for k,x in alarm["first"].items() if k!="prefix"}
    assert v.replay(b["telemetry"],row["args"],g.RULE,i["planned"])==alarm
    assert z["integrator"]=="implicitfast" and z["dt"]==.002 and z["joints"]==["jaw_l","jaw_r"]
    samples=z["samples"];assert samples
    assert all(x["step"]<y["step"] for x,y in zip(samples,samples[1:]))
    for x in samples:
        assert abs(x["state_after_time"]-x["solve_time"]-z["dt"])<1e-10
        assert x["reconciliation_max"]<=TOL and x["full_projection_max"]<=TOL
        np.testing.assert_allclose(sum(np.asarray(y) for y in x["groups_N"].values()),x["constraint_N"],atol=TOL,rtol=0)
        for k in GROUPS[:4]:
            p=sum((np.asarray(y["jaw_N"]) for y in x["contacts"] if y["group"]==k),start=np.zeros(2))
            np.testing.assert_allclose(p,x["groups_N"][k],atol=TOL,rtol=0)
        assert len(x["pos_before_m"])==len(x["pos_after_m"])==2
        # Every archived normal sum independently matches cached jaw/object contact magnitudes.
        np.testing.assert_allclose(sum(y["wrench_local"][0] for y in x["contacts"] if y["group"]=="jaw_object"),
                                  sum(x["normal_N"]),atol=TOL,rtol=0)
    for k in ("release","terminal"):
        end=z[k];assert end is not None
        x=next(x for x in samples if x["step"]==end["sample_step"])
        assert end["opening_after_m"]==sum(x["pos_after_m"])
        assert end["normal_sum_N"]==sum(x["normal_N"])
        assert x["phase"]==("release" if k=="release" else "retreat")
        assert x["step"]==b["telemetry"]["phase_end"][x["phase"]]
    e=z["release"];t=z["terminal"]
    assert f.p.pick.separated(e["separation_after_m"],e["normal_sum_N"])==b["released"]
    assert t["separation_after_m"]==b["gap"] and t["sample_step"]==b["steps"]

def sat(x):
    return min(x["ctrl"])>=1.999 and sum(x["pos_before_m"])<.06

def endpoint(x):
    return dict(step=x["step"],phase=x["phase"],opening_before_mm=1000*sum(x["pos_before_m"]),
                opening_after_mm=1000*sum(x["pos_after_m"]),
                delta_um=1e6*(sum(x["pos_after_m"])-sum(x["pos_before_m"])),
                normal_sum_N=sum(x["normal_N"]),desk_N=x["desk_N"],ctrl=x["ctrl"],
                actuator_N=x["actuator_N"],constraint_N=x["constraint_N"],passive_N=x["passive_N"],
                bias_N=x["bias_N"],smooth_N=x["smooth_N"],qacc=x["qacc_m_s2"],
                groups_N=x["groups_N"],contacts=x["contacts"])

def stats(x):
    return dict(n=len(x),min=min(x,default=None),median=float(np.median(x)) if x else None,max=max(x,default=None))

def describe(rows,detail=True):
    n=Counter();statuses=Counter();by={};cases=[];maximum=0.;maxfull=0.
    for row in rows:
        if not row["runs"]:
            n["reject"]+=1;statuses[row["status"]]+=1
            if row["status"]=="clean_observation_reject":n["observation_reject_"+row["observation_reject"]["reason"]]+=1
            continue
        a,b=row["runs"];z=b["constraint_audit"];w=b["withdrawal"];abort=b["intervention"]["abort"] is not None
        statuses[w["status"]]+=1
        for key,val in dict(strict=b["success"],collision=b["collision"],high=b["peak"]>2,release_failure=not b["released"],
            abort=abort,safe=v.safe(b),unsafe=abort and not v.safe(b),exact_pair=True).items():n[key]+=int(val)
        group=("abort" if abort else "no_abort")+("_released" if b["released"] else "_unreleased")
        samples=z["samples"];rel=next(x for x in samples if x["step"]==z["release"]["sample_step"])
        terminal=samples[-1];ss=[x for x in samples if sat(x)]
        maximum=max(maximum,max(x["reconciliation_max"] for x in samples))
        maxfull=max(maxfull,max(x["full_projection_max"] for x in samples))
        o=by.setdefault(group,dict(opening=[],normal=[],obj_left=[],obj_right=[],constraint_left=[],constraint_right=[],
                     actuator_left=[],actuator_right=[],sat_count=[],sat_oppose=[],sat_exceed=[],sat_dual=[],release_sat=[]))
        o["opening"].append(1000*sum(rel["pos_before_m"]));o["normal"].append(sum(rel["normal_N"]))
        for idx,side in enumerate(("left","right")):
            o["obj_"+side].append(rel["groups_N"]["jaw_object"][idx])
            o["constraint_"+side].append(rel["constraint_N"][idx])
            o["actuator_"+side].append(rel["actuator_N"][idx])
        o["sat_count"].append(len(ss));o["release_sat"].append(int(sat(rel)))
        n[group]+=1
        oppose=[x for x in ss if any(y<0 for y in x["groups_N"]["jaw_object"])]
        dual=[x for x in ss if all(y<0 for y in x["groups_N"]["jaw_object"])]
        exceed=[x for x in ss if any(a>0 and -y>=a for y,a in zip(x["groups_N"]["jaw_object"],x["actuator_N"]))]
        o["sat_oppose"].append(len(oppose));o["sat_dual"].append(len(dual));o["sat_exceed"].append(len(exceed))
        if detail and (not b["released"] or w["status"] in ("no_eligible_window","time_budget")):
            cases.append(dict(args=row["args"],group=group,status=w["status"],safe=v.safe(b),collision=b["collision"],
                 release_separation_mm=1000*z["release"]["separation_after_m"],final_separation_mm=1000*b["gap"],
                 saturated_samples=len(ss),opposing_samples=len(oppose),dual_opposition_samples=len(dual),object_exceeds_actuator_samples=len(exceed),
                 release=endpoint(rel),terminal=endpoint(terminal)))
    return dict(n=len(rows),counts=dict(n),status=dict(statuses),groups={k:{j:stats(x) for j,x in q.items()} for k,q in by.items()},
                max_reconciliation=maximum,max_full_projection=maxfull,actual=sum(len(r["runs"]) for r in rows)),cases

def summarize(rows):
    a,cases=describe(rows)
    return dict(all=a,by_shape_mass={f"{s}_{m}":describe([r for r in rows if r["args"][1]==s and r["args"][-1]==m],False)[0]
                                    for s in c.ARMS for m in MASSES},rule=g.RULE),cases

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=(*SIZES,"historical"),required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--read",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.split=="historical":
        if a.read:
            rows=json.loads(lzma.decompress((a.read/"replay.json.xz").read_bytes()))
        else:
            rows=[simulate(args) for args in HISTORICAL]
            (a.out/"replay.json.xz").write_bytes(lzma.compress(c.canonical(rows),preset=4))
        assert [tuple(row["args"]) for row in rows]==list(HISTORICAL)
        for r in rows:verify(r)
    else:
        if not a.read:collect(a.split,a.out,a.workers)
        rows=load(a.read or a.out,a.split)
    summary,cases=summarize(rows)
    f.live.m.write(a.out/"summary.json",summary);f.live.m.write(a.out/"cases.json",cases)

if __name__=="__main__":main()
