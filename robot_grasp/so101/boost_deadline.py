"""Paired boost timing and timestamp-consistent causal packet replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from robot_grasp.robots import shear_boost as b

p=b.p
DT=p.pick.bench.DT
DIMS={"dev":((52,25,20),(61,31,23),(67,37,27)),
      "holdout":((55,24,20),(58,27,21),(63,32,24),(69,36,26),(72,39,30))}
SEEDS={"dev":range(6091000,6091004),"holdout":range(6090100,6090112)}
PHYSICS={"50g_mu1.6":(.05,1.6),"65g_mu1.0":(.065,1.),
         "85g_mu1.3":(.085,1.3),"100g_mu1.0":(.10,1.),"115g_mu1.0":(.115,1.)}
MODES=("low","boost100","boost140","boost180")
STEPS=(None,50,70,90)
DEADLINES=(50,70,90)
HAZARDS=("collision","high_load","release_failure","finger_desk")
DRAWS=128
LATE_POLICIES=("late_old","late_extended","sequential")


def channel_rng(obs):
    return np.random.default_rng([6091,obs["seed"],int(obs["identity"].split("_")[-1])])


def realization(rng):
    """Draw shared bias and all seven noise/drop slots once; true readings arrive later."""
    bias=float(rng.normal(0,.08))
    noise=rng.normal(0,.12,7)
    keep=rng.random(7)>=.25
    return bias,noise,keep


def received(samples,channel,deadline):
    if deadline not in DEADLINES:
        raise ValueError("deadline must be one of the three cutoffs")
    n=deadline//10-2
    if len(samples)<n:
        raise ValueError("future or missing source sample")
    bias,noise,keep=channel
    return [float(max(0.,v+bias+z)) if k else None
            for v,z,k in zip(samples[:n],noise[:n],keep[:n])]


def wants_high(packets,min_valid=1):
    valid=[x for x in packets if x is not None]
    return len(valid)<min_valid or float(np.median(valid))>.735


def at_deadline(mode,deadline,packets,late):
    """Return True for boost now, False for stay low, None for no final decision."""
    if mode=="binary100":
        return wants_high(packets) if deadline==50 else None
    if late not in DEADLINES[1:]:
        raise ValueError("late deadline invalid")
    if mode=="late_old":
        return wants_high(packets[:3]) if deadline==late else None
    if mode=="late_extended":
        return wants_high(packets) if deadline==late else None
    if mode=="sequential":
        if deadline==50:
            return True if wants_high(packets) else None
        if deadline==late:
            return wants_high(packets,3)
        return None
    raise ValueError("invalid policy")


def policy_modes(late):
    return ("binary100",)+LATE_POLICIES if late is not None else ("binary100",)


def decision_record(mode,late,samples,channel):
    trace=[]
    for t in DEADLINES:
        if t!=50 and t!=late:
            continue
        if mode in ("late_old","late_extended") and t!=late:
            continue
        if mode=="binary100" and t!=50:
            continue
        packets=received(samples,channel,t)
        # late_old does not use or log more than the old cutoff.
        if mode=="late_old":
            packets=packets[:3]
        result=at_deadline(mode,t,packets,late)
        trace.append(dict(step=t,packets=packets,boost=result))
        if result is not None:
            return STEPS.index(t) if result else 0,trace
    raise ValueError("no final decision")


class Trial(p.PhysicalTrial):
    expected_high_drive = .85
    late=None
    draw_index=0

    def measure_grip(self,obs,paths,mode):
        self.mode=mode
        self.switch=STEPS[MODES.index(mode)] if mode in MODES else None
        self.trace=[]
        self.channel=None
        if mode not in MODES:
            rng=channel_rng(obs)
            for _ in range(self.draw_index+1):
                self.channel=realization(rng)
        self.finished=mode in MODES
        self.samples=[]
        self.prefix=hashlib.sha256()
        self.prefixes={}
        self.high_steps=0
        self.normal_integral=0.
        self.drive_integral=0.
        self.phase_load={}
        record=super().measure_grip(obs,paths,.60)
        record.update(mode=mode,switch=self.switch,high_steps=self.high_steps,
                      samples=self.samples,prefixes=self.prefixes,decision=self.trace,
                      normal_Ns=self.normal_integral,drive_Ns=self.drive_integral,
                      stage_normal_Ns=self.phase_load)
        return record

    def contact_sample(self,phase):
        f,desk,bad=super().contact_sample(phase)
        load=float(sum(f))*DT
        self.normal_integral+=load
        self.phase_load[phase]=self.phase_load.get(phase,0.)+load
        drive=-self.signs*self.d.qfrc_actuator[self.dofs]
        self.drive_integral+=float(np.maximum(drive,0).sum())*DT
        count=self.count["lift"]
        if phase in ("lift","carry","place"):
            high=self.switch is not None and (phase!="lift" or count>self.switch)
            target=self.expected_high_drive if high else .60
            if not np.allclose(drive,target,atol=1e-12,rtol=0):
                raise ValueError("wrong actual drive")
            self.high_steps+=int(high)
        if count<=90 and phase not in ("carry","place","release","retreat"):
            self.prefix.update(bytes.fromhex(p.pick.support.state_digest(self.d.qpos,self.d.qvel,self.d.ctrl)))
        if phase=="lift" and count in range(10,91,10):
            self.samples.append(dict(step=count,shear_N=b.pad_shear(self.m,self.d,self.pad),
                normal_N=f.tolist(),desk_N=float(desk),rise_m=float(self.d.xpos[self.body,2])-self.initial_z))
            if count in DEADLINES:
                self.prefixes[str(count)]=self.prefix.hexdigest()
                if not self.finished and (count==50 or count==self.late):
                    mode=self.mode
                    if not (mode in ("late_old","late_extended") and count!=self.late) and not (mode=="binary100" and count!=50):
                        packets=received([s["shear_N"] for s in self.samples],self.channel,count)
                        if mode=="late_old": packets=packets[:3]
                        answer=at_deadline(mode,count,packets,self.late)
                        self.trace.append(dict(step=count,packets=packets,boost=answer))
                        if answer is not None:
                            self.finished=True
                            if answer: self.switch=count
                if count==self.switch:
                    self.nominal=.85
        return f,desk,bad


def block(job):
    b.collect_block(job,DIMS,SEEDS,Trial,MODES,physics=PHYSICS)
    print(*job[:3],"complete",flush=True)


def collect(split,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    jobs=[(split,i,j,out) for i in range(len(DIMS[split])) for j in range(0,len(SEEDS[split]),2)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def groups(rows):
    for row in rows:
        for k in PHYSICS:
            yield row["input"],k,row["arms"]["so101"]["values"].get(k,[None]*4)


def validate(rows,split):
    expected={(f"{split}_{i}",s):dims for i,dims in enumerate(DIMS[split]) for s in SEEDS[split]}
    p.validate_pairs(rows,expected,arms=("so101",),physics=PHYSICS,grips=(.60,)*4)
    for obs,k,g in groups(rows):
        if not g[0]: continue
        ref=g[0]
        for i,v in enumerate(g):
            t=STEPS[i]
            assert v["mode"]==MODES[i] and v["switch"]==t
            assert v["high_steps"]==(1900-t if t is not None else 0)
            assert v["windows"]==ref["windows"] and not v["decision"]
            assert len(v["samples"])==9 and set(v["prefixes"])=={"50","70","90"}
            for deadline in DEADLINES:
                if t is None or deadline<=t:
                    assert v["prefixes"][str(deadline)]==ref["prefixes"][str(deadline)]
                    assert v["samples"][:deadline//10]==ref["samples"][:deadline//10]
            assert np.isfinite([v["normal_Ns"],v["drive_Ns"]]).all()
            assert min(v["normal_Ns"],v["drive_Ns"])>=0
            assert abs(sum(v["stage_normal_Ns"].values())-v["normal_Ns"])<1e-8


def metrics(run):
    q=p.flags(run)
    q["clean"]=q["strict"] and not (q["high_load"] or q["finger_desk"])
    return dict(**q,peak_N=run["result"]["peak_finger_N"] if run else 0.,
                normal_Ns=run["normal_Ns"] if run else 0.,drive_Ns=run["drive_Ns"] if run else 0.)


def regression(actions,choice,reference=1):
    base,other=actions[reference],actions[choice]
    return dict(strict_removed=int(base["strict"] and not other["strict"]),
                clean_removed=int(base["clean"] and not other["clean"]),
                strict_new=int(other["strict"] and not base["strict"]),
                clean_new=int(other["clean"] and not base["clean"]),
                **{k+"_new":int(other[k] and not base[k]) for k in HAZARDS},
                **{k+"_removed":int(base[k] and not other[k]) for k in HAZARDS})


def admissible(changes):
    return not any(changes[k] for k in ("strict_removed","clean_removed",*(k+"_new" for k in HAZARDS)))


def freeze(rows):
    validate(rows,"dev")
    a=[list(map(metrics,g)) for _,_,g in groups(rows)]
    pairs={str(t):{k:sum(regression(v,STEPS.index(t))[k] for v in a)
                   for k in regression(a[0],1)} for t in DEADLINES[1:]}
    late=max((t for t in DEADLINES[1:] if admissible(pairs[str(t)])),default=None)
    return dict(late=late,dev_pairs=pairs)


def per_case(obs,key,g,late):
    a=list(map(metrics,g))
    modes=policy_modes(late)
    counts={m:np.zeros(4,dtype=int) for m in modes}
    checks=(("binary100","sequential"),("late_old","late_extended")) if late is not None else ()
    pairs={f"{u}_to_{v}":dict.fromkeys(regression(a,1),0) for u,v in checks}
    available={str(t):np.zeros(t//10-1,dtype=int) for t in DEADLINES}
    if g[0]:
        source=[s["shear_N"] for s in g[0]["samples"]]
        rng=channel_rng(obs)
        for _ in range(DRAWS):
            ch=realization(rng)
            for t in DEADLINES:
                n=sum(x is not None for x in received(source,ch,t))
                available[str(t)][n]+=1
            choices={}
            for m in modes:
                i,_=decision_record(m,late,source,ch)
                counts[m][i]+=1
                choices[m]=i
            for u,v in checks:
                entry=pairs[f"{u}_to_{v}"]
                for k,val in regression(a,choices[v],choices[u]).items(): entry[k]+=val
    else:
        for v in counts.values(): v[1]=DRAWS
    return dict(identity=obs["identity"],seed=obs["seed"],physics=key,actions=a,
        policy_counts={k:x.tolist() for k,x in counts.items()},
        available={k:x.tolist() for k,x in available.items()},policy_pairs=pairs,
        cutoff_samples=[g[0]["samples"][t//10-1] for t in DEADLINES] if g[0] else None)


def describe(records,late):
    fields=tuple(records[0]["actions"][0])
    n=len(records)
    d=dict(n=n,oracle=sum(any(a["strict"] for a in r["actions"]) for r in records))
    d["fixed"]={}
    for i,m in enumerate(MODES):
        actions=[r["actions"][i] for r in records]
        d["fixed"][m]=dict(**{k:float(np.mean([a[k] for a in actions])) for k in fields},
                           max_peak_N=max(a["peak_N"] for a in actions),
                           paired_vs_100={k:sum(regression(r["actions"],i)[k] for r in records)
                                          for k in regression(records[0]["actions"],i)})
    d["policy"]={}
    for m in policy_modes(late):
        counts=np.asarray([r["policy_counts"][m] for r in records])
        d["policy"][m]=dict(**{k:float(np.mean([np.dot([a[k] for a in r["actions"]],v/DRAWS)
                      for r,v in zip(records,counts)])) for k in fields},
                       action_rates=(counts.mean(0)/DRAWS).tolist(),
                       paired_vs_100={k:int(sum(np.dot([regression(r["actions"],i)[k] for i in range(4)],v)
                                      for r,v in zip(records,counts))) for k in regression(records[0]["actions"],1)})
    d["policy_pairs"]={pair:{k:sum(r["policy_pairs"][pair][k] for r in records)
                             for k in records[0]["policy_pairs"][pair]} for pair in records[0]["policy_pairs"]}
    d["available"]={str(t):np.sum([r["available"][str(t)] for r in records],axis=0).tolist() for t in DEADLINES}
    d["cutoffs"]={}
    for j,t in enumerate(DEADLINES):
        v=[r["cutoff_samples"][j] for r in records if r["cutoff_samples"] is not None]
        d["cutoffs"][str(t)]=dict(n=len(v),
            both_below_001N=sum(max(x["normal_N"])<.01 for x in v),
            mean_rise_m=float(np.mean([x["rise_m"] for x in v])) if v else None,
            min_rise_m=min((x["rise_m"] for x in v),default=None))
    return d


def summarize(rows,split,frozen):
    validate(rows,split)
    late=frozen["late"]
    rec=[per_case(o,k,g,late) for o,k,g in groups(rows)]
    return dict(split=split,draws_per_case=DRAWS,frozen=frozen,all=describe(rec,late),
                by_physics={k:describe([r for r in rec if r["physics"]==k],late) for k in PHYSICS},
                by_seed={str(s):describe([r for r in rec if r["seed"]==s],late) for s in SEEDS[split]},
                by_identity={k:describe([r for r in rec if r["identity"]==k],late)
                             for k in sorted({r["identity"] for r in rec})},records=rec)


def audit(rows,frozen,out):
    row=next(r for r in rows if r["input"]["identity"]=="holdout_0" and r["input"]["seed"]==6090100)
    obs=row["input"]; item=p.pick.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
    e=Trial("so101",item);e.late=frozen["late"]
    modes=policy_modes(e.late)
    result=p.run_arm(e,obs,grips=modes,physics=PHYSICS)
    assert result["status"]==row["arms"]["so101"]["status"]=="admitted"
    assert result["path_hash"]==row["arms"]["so101"]["path_hash"]
    checked=[]
    for k,runs in result["values"].items():
        expected=row["arms"]["so101"]["values"][k]
        samples=[s["shear_N"] for s in expected[0]["samples"]]
        ch=realization(channel_rng(obs))
        assert tuple(r["mode"] for r in runs)==modes
        for r in runs:
            action,trace=decision_record(r["mode"],e.late,samples,ch)
            assert r["decision"]==trace and r["switch"]==STEPS[action]
            reference=expected[action]
            assert json.loads(json.dumps({k:v for k,v in r.items() if k not in ("mode","decision")}))=={k:v for k,v in reference.items() if k not in ("mode","decision")}
            checked.append(dict(physics=k,mode=r["mode"],switch=r["switch"],decision=trace))
    assert len(checked)==5*len(modes)
    write(out/"online-parity.json",dict(input=obs,arms={"so101":result},checked=checked))


def audit_late(rows,frozen,out):
    """Coverage audit: first sequential late action, selected by decision only."""
    late=frozen["late"]
    if late is None: return
    for row in rows:
        obs=row["input"]
        for k in PHYSICS:
            expected=row["arms"]["so101"]["values"].get(k)
            if not expected: continue
            samples=[s["shear_N"] for s in expected[0]["samples"]]
            rng=channel_rng(obs)
            for j in range(DRAWS):
                ch=realization(rng)
                action,trace=decision_record("sequential",late,samples,ch)
                if STEPS[action]!=late: continue
                item=p.pick.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
                env=Trial("so101",item);env.late=late;env.draw_index=j
                result=p.run_arm(env,obs,grips=("sequential",),physics={k:PHYSICS[k]})
                assert result["path_hash"]==row["arms"]["so101"]["path_hash"]
                r=result["values"][k][0]
                assert r["decision"]==trace and r["switch"]==late
                reference=expected[action]
                assert json.loads(json.dumps({k:v for k,v in r.items() if k not in ("mode","decision")}))=={k:v for k,v in reference.items() if k not in ("mode","decision")}
                write(out/"online-late-parity.json",dict(input=obs,physics=k,draw=j,
                    decision=trace,arms={"so101":result}))
                return
    raise ValueError("no sequential late action in audit cohort")


def write(path,x):
    path.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=tuple(DIMS),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--read",type=Path)
    parser.add_argument("--frozen",type=Path)
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--audit-late",action="store_true")
    ns=parser.parse_args()
    ns.out.mkdir(parents=True,exist_ok=True)
    if not ns.read: collect(ns.split,ns.out,ns.workers)
    rows=p.cal.load(ns.read or ns.out)
    if ns.split=="dev":
        frozen=freeze(rows)
        write(ns.out/"frozen.json",frozen)
    else:
        frozen=json.loads(ns.frozen.read_text())
    write(ns.out/"summary.json",summarize(rows,ns.split,frozen))
    if ns.audit: audit(rows,frozen,ns.out)
    if ns.audit_late: audit_late(rows,frozen,ns.out)


if __name__=="__main__":
    main()
