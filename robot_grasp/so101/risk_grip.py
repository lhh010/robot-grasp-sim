"""Direct per-action risk and normal-load prediction with blocked calibration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from robot_grasp.robots import shear_channel as c

b,p=c.b,c.p
DIMS={"train":((53,25,18),(59,29,22),(63,34,24),(65,38,27)),
      "calibration":((56,27,20),(60,32,23),(68,36,25)),
      "holdout":((54,24,19),(58,28,22),(64,30,24),(66,35,26),(71,39,29))}
SEEDS={"train":range(6081000,6081004),"calibration":range(6082000,6082004),
       "holdout":range(6080100,6080112)}
PHYSICS={"50g_mu1.6":(.05,1.6),"65g_mu1.0":(.065,1.),
         "85g_mu1.3":(.085,1.3),"100g_mu1.0":(.10,1.),"115g_mu1.0":(.115,1.)}
TARGETS=(.60,.75,.85)
MODES=("low","late75","late85")
FEATURES=("available","mean","median","std","top","span","anisotropy")
DRAWS=128
POLICIES=("ideal","noisy","binary","learned")
OUTCOMES=("strict","clean","collision","high_load","release_failure","finger_desk")
CONF=(.70,.80,.90,.95,.98)
RISK=(.02,.05,.10,.20,.30)
DT=p.pick.bench.DT


def rule(samples):
    valid=[x for x in samples if x is not None]
    if not valid:
        return 2
    middle=float(np.median(valid))
    return 2 if middle>.98 else int(middle>.735)


def features(obs,packets):
    o,q=obs["observation"],obs["candidate"]
    return np.r_[c.features(packets),o["top_m"],q["raw_span_m"],o["anisotropy"]]


def eval_rng(obs, prefix=6081):
    return np.random.default_rng([prefix,obs["seed"],int(obs["identity"].split("_")[-1])])


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-60,60)))


def predict(model, features_array):
    x=(np.asarray(features_array)-model["center"])/model["scale"]
    design=np.concatenate((np.ones((*x.shape[:-1],1)),x),axis=-1)
    probabilities=sigmoid(design@np.asarray(model["weights"])).reshape((*x.shape[:-1],3,len(OUTCOMES)))
    load=np.maximum(0.,np.expm1(design@np.asarray(model["load_weights"])))
    return probabilities,load


def learned_select(prob,load,nonempty,gate):
    shape=prob.shape[:-2]
    if gate is None:
        return np.full(shape,2,dtype=int)
    conf,risk=gate
    eligible=((prob[...,:2,:2]>=conf).all(-1)&(prob[...,:2,2:]<=risk).all(-1)
              &(load[...,:2]+.05<=load[...,2,None])&np.asarray(nonempty)[...,None])
    cost=np.where(eligible,load[...,:2],np.inf)
    return np.where(eligible.any(-1),cost.argmin(-1),2)


def decide(mode,model,obs,packets):
    if mode=="noisy": return rule(packets)
    if mode=="binary": return 0 if rule(packets)==0 else 2
    if mode!="learned": raise ValueError("unknown policy")
    x=features(obs,packets)
    prob,load=predict(model,x)
    return int(learned_select(prob,load,x[0]>0,model["gate"]))


class Trial(p.PhysicalTrial):
    online_model=None

    def measure_grip(self,obs,paths,mode):
        self.mode=mode
        self.obs=obs
        self.target=TARGETS[MODES.index(mode)] if mode in MODES else None
        self.shear=[]
        self.packets=None
        self.prefix=hashlib.sha256()
        self.done=False
        self.after=0
        self.normal_integral=0.
        self.drive_integral=0.
        self.phase_load={}
        record=super().measure_grip(obs,paths,.60)
        record.update(mode=mode,target=self.target,after=self.after,shear_N=self.shear,
            packets=self.packets,prefix_sha256=self.prefix.hexdigest(),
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
        if not self.done:
            self.prefix.update(bytes.fromhex(p.pick.support.state_digest(self.d.qpos,self.d.qvel,self.d.ctrl)))
        count=self.count["lift"]
        if phase=="lift" and count in (10,20,30,40,50):
            self.shear.append(b.pad_shear(self.m,self.d,self.pad))
            if count==50:
                if self.mode in ("noisy","binary","learned"):
                    self.packets=c.receive(self.shear[:3],eval_rng(self.obs))
                    action=decide(self.mode,self.online_model,self.obs,self.packets)
                    self.target=TARGETS[action]
                self.nominal=self.target
                self.done=True
        elif phase in ("carry","place") or (phase=="lift" and count>50):
            if not np.allclose(drive,self.target,atol=1e-12,rtol=0):
                raise ValueError("wrong post-switch drive")
            self.after+=1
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
        for key in PHYSICS:
            yield row["input"],key,row["arms"]["so101"]["values"].get(key,[None]*3)


def clean(run):
    q=p.flags(run)
    return q["strict"] and not (q["high_load"] or q["finger_desk"])


def validate(rows,split):
    expected={(f"{split}_{i}",s):dims for i,dims in enumerate(DIMS[split]) for s in SEEDS[split]}
    p.validate_pairs(rows,expected,arms=("so101",),physics=PHYSICS,grips=(.60,)*3)
    for obs,key,g in groups(rows):
        if not g[0]:
            continue
        assert len({r["prefix_sha256"] for r in g})==1
        for i,r in enumerate(g):
            assert (r["mode"],r["target"],r["after"])==(MODES[i],TARGETS[i],1850)
            assert r["windows"]==g[0]["windows"] and r["shear_N"]==g[0]["shear_N"]
            assert len(r["shear_N"])==5 and r["packets"] is None
            assert np.isfinite([r["normal_Ns"],r["drive_Ns"]]).all()
            assert min(r["normal_Ns"],r["drive_Ns"])>=0
            assert abs(sum(r["stage_normal_Ns"].values())-r["normal_Ns"])<1e-8


def row_metrics(run):
    q=p.flags(run)
    return dict(**q,clean=clean(run),peak_N=run["result"]["peak_finger_N"] if run else 0.,
                normal_Ns=run["normal_Ns"] if run else 0.,drive_Ns=run["drive_Ns"] if run else 0.)


def samples(obs,g,prefix=6081):
    if not g[0]:
        return np.zeros((DRAWS,len(FEATURES))),[[None]*3]*DRAWS
    rng=eval_rng(obs,prefix)
    packets=[c.receive(g[0]["shear_N"][:3],rng) for _ in range(DRAWS)]
    return np.array([features(obs,x) for x in packets]),packets


def train(rows):
    validate(rows,"train")
    x,y,z=[],[],[]
    for obs,key,g in groups(rows):
        if not g[0]: continue
        x.append(samples(obs,g,6080)[0])
        metrics=list(map(row_metrics,g))
        y.append(np.tile([a[k] for a in metrics for k in OUTCOMES],(DRAWS,1)))
        z.append(np.tile([np.log1p(a["normal_Ns"]) for a in metrics],(DRAWS,1)))
    x,y,z=map(np.concatenate,(x,y,z))
    center,scale=x.mean(0),np.maximum(x.std(0),1e-4)
    a=np.column_stack((np.ones(len(x)),(x-center)/scale))
    weights=np.zeros((a.shape[1],y.shape[1]))
    for _ in range(600):
        grad=a.T@(sigmoid(a@weights)-y)/len(a)
        grad[1:]+=.01*weights[1:]
        weights-=.12*grad
    penalty=np.diag([0.]+[.01]*(a.shape[1]-1))
    loads=np.linalg.solve(a.T@a/len(a)+penalty,a.T@z/len(a))
    return dict(features=FEATURES,outcomes=OUTCOMES,center=center.tolist(),scale=scale.tolist(),
                weights=weights.tolist(),load_weights=loads.tolist(),draws=len(x),
                contexts=len(x)//DRAWS,positives=y.sum(0).reshape(3,-1).astype(int).tolist(),
                steps=600,l2=.01,rate=.12)


def prepared(rows,model):
    for obs,key,g in groups(rows):
        x,packets=samples(obs,g)
        prob,load=predict(model,x)
        yield obs,key,g,list(map(row_metrics,g)),x,packets,prob,load


def changes(actions,reference,selected):
    ret={}
    for k in OUTCOMES:
        v=np.asarray([a[k] for a in actions],dtype=bool)
        q=v[selected]
        ret[k+"_new"]=int(np.sum(q&~v[reference]))
        ret[k+"_removed"]=int(np.sum(~q&v[reference]))
    return ret


def calibrate(rows,model):
    validate(rows,"calibration")
    cohort=list(prepared(rows,model))
    trials=[]
    for gate in [None]+[(conf,risk) for conf in CONF for risk in RISK]:
        totals={k+"_new":0 for k in OUTCOMES}|{k+"_removed":0 for k in OUTCOMES}
        load=0.; counts=np.zeros(3,dtype=int)
        for _,_,g,actions,x,_,probs,loads in cohort:
            chosen=learned_select(probs,loads,x[:,0]>0,gate)
            counts+=np.bincount(chosen,minlength=3)
            load+=float(np.asarray([a["normal_Ns"] for a in actions])[chosen].sum())
            for k,v in changes(actions,2,chosen).items(): totals[k]+=v
        passed=not any(totals[k] for k in ("strict_removed","clean_removed",
                        "collision_new","high_load_new","release_failure_new","finger_desk_new"))
        trials.append(dict(gate=gate,passed=passed,normal_Ns=load/(len(cohort)*DRAWS),
                           counts=counts.tolist(),**totals))
    winner=min((r for r in trials if r["passed"]),key=lambda r:(r["normal_Ns"],
                  r["gate"] is not None,-r["gate"][0] if r["gate"] else 0,
                  r["gate"][1] if r["gate"] else 0))
    return dict(**model,gate=winner["gate"],calibration=trials)


def replay(row,model):
    obs,key,g,actions,x,packets,prob,load=row
    if g[0]:
        noisy=np.array([rule(s) for s in packets])
        choices=dict(ideal=np.full(DRAWS,rule(g[0]["shear_N"][-3:])),
                     noisy=noisy,binary=np.where(noisy==0,0,2),
                     learned=learned_select(prob,load,x[:,0]>0,model["gate"]))
    else:
        choices={m:np.full(DRAWS,2) for m in POLICIES}
    actual=np.array([[a[k] for k in OUTCOMES] for a in actions])
    true_load=np.array([a["normal_Ns"] for a in actions])
    return dict(identity=obs["identity"],seed=obs["seed"],physics=key,actions=actions,
                policy_counts={m:np.bincount(v,minlength=3).tolist() for m,v in choices.items()},
                paired={m:changes(actions,2,v) for m,v in choices.items()},
                brier=((prob-actual)**2).mean(0).tolist() if g[0] else None,
                mean_prob=prob.mean(0).tolist() if g[0] else None,
                load_mae=np.abs(load-true_load).mean(0).tolist() if g[0] else None)


def describe(records):
    fields=tuple(records[0]["actions"][0])
    out=dict(n=len(records),oracle=sum(any(a["strict"] for a in r["actions"]) for r in records),
             clean_oracle=sum(any(a["clean"] for a in r["actions"]) for r in records))
    out["fixed"]={m:{k:float(np.mean([r["actions"][i][k] for r in records])) for k in fields}
                  for i,m in enumerate(MODES)}
    out["policy"]={}
    for m in POLICIES:
        counts=np.asarray([r["policy_counts"][m] for r in records])/DRAWS
        out["policy"][m]=dict(**{k:float(np.mean([np.dot([a[k] for a in r["actions"]],v)
                        for r,v in zip(records,counts)])) for k in fields},
                        action_rates=counts.mean(0).tolist(),
                        paired_vs_high={k:sum(r["paired"][m][k] for r in records)
                                        for k in records[0]["paired"][m]})
    for k in ("brier","mean_prob","load_mae"):
        v=[r[k] for r in records if r[k] is not None]
        out[k]=np.mean(v,0).tolist() if v else None
    return out


def summarize(rows,split,model):
    validate(rows,split)
    rec=[replay(r,model) for r in prepared(rows,model)]
    return dict(split=split,draws_per_case=DRAWS,all=describe(rec),
                by_physics={k:describe([r for r in rec if r["physics"]==k]) for k in PHYSICS},
                by_identity={k:describe([r for r in rec if r["identity"]==k]) for k in sorted({r["identity"] for r in rec})},
                by_seed={str(s):describe([r for r in rec if r["seed"]==s]) for s in SEEDS[split]},records=rec)


def audit(rows,model,out):
    o=next(r for r in rows if r["input"]["identity"]=="holdout_0" and r["input"]["seed"]==6080100)
    obs=o["input"]; item=p.pick.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
    e=Trial("so101",item);e.online_model=model
    result=p.run_arm(e,obs,grips=("noisy","binary","learned"),physics=PHYSICS)
    assert result["status"]==o["arms"]["so101"]["status"]=="admitted"
    assert result["path_hash"]==o["arms"]["so101"]["path_hash"]
    checked=[]
    for key,runs in result["values"].items():
        expected=o["arms"]["so101"]["values"][key]
        assert tuple(r["mode"] for r in runs)==("noisy","binary","learned")
        # Derive the decision independently from archived common-prefix samples.
        x,offline_packets=samples(obs,expected)
        packets=offline_packets[0]
        prob,loads=predict(model,x)
        noisy=rule(packets)
        offline={"noisy":noisy,"binary":0 if noisy==0 else 2,
                 "learned":int(learned_select(prob,loads,x[:,0]>0,model["gate"])[0])}
        for r in runs:
            action=offline[r["mode"]]
            assert r["packets"]==packets and r["target"]==TARGETS[action]
            reference=expected[action]
            assert json.loads(json.dumps({k:v for k,v in r.items() if k not in ("mode","packets")}))=={k:v for k,v in reference.items() if k not in ("mode","packets")}
            checked.append(dict(physics=key,mode=r["mode"],target=r["target"],packets=packets))
    assert len(checked)==15
    write(out/"online-parity.json",dict(input=obs,arms={"so101":result},checked=checked))


def write(path,x):
    path.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--split",choices=tuple(DIMS),required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--read",type=Path)
    a.add_argument("--model",type=Path)
    a.add_argument("--workers",type=int,default=7)
    a.add_argument("--audit",action="store_true")
    n=a.parse_args()
    n.out.mkdir(parents=True,exist_ok=True)
    if not n.read: collect(n.split,n.out,n.workers)
    rows=p.cal.load(n.read or n.out)
    if n.split=="train":
        model=train(rows)
        write(n.out/"model.json",model)
    else:
        model=json.loads(n.model.read_text())
        if n.split=="calibration":
            model=calibrate(rows,model)
            write(n.out/"model.json",model)
        write(n.out/"summary.json",summarize(rows,n.split,model))
        if n.audit: audit(rows,model,n.out)


if __name__=="__main__":
    main()
