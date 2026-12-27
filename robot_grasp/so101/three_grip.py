"""Three physically evaluated late grip targets, paired noisy-channel selector."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from robot_grasp.robots import shear_channel as c
from robot_grasp.robots import heavy_timing as h

b,p=c.b,c.p
DIMS={"dev":((58,23,18),(55,28,21),(61,33,23),(66,37,26)),
      "holdout":((57,24,20),(54,26,19),(62,31,22),(67,35,24),(70,39,28))}
SEEDS={"dev":range(6071000,6071004),"holdout":range(6070100,6070112)}
PHYSICS={"50g_mu1.6":(.05,1.6),"65g_mu1.0":(.065,1.),
         "85g_mu1.3":(.085,1.3),"100g_mu1.0":(.10,1.),"115g_mu1.0":(.115,1.)}
TARGETS=(.60,.75,.85)
MODES=("low","late75","late85")
FEATURES=("available","mean","median","std","top","span","anisotropy")
DRAWS=128
POLICIES=("ideal","noisy","learned")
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


def softmax(z):
    z=z-np.max(z,axis=-1,keepdims=True)
    x=np.exp(z)
    return x/x.sum(axis=-1,keepdims=True)


def prediction(model,obs,packets):
    if not any(x is not None for x in packets):
        return 2
    x=(features(obs,packets)-np.asarray(model["center"]))/np.asarray(model["scale"])
    return int(np.argmax(np.r_[1.,x]@np.asarray(model["weights"])))


def eval_rng(obs):
    return np.random.default_rng([6071,obs["seed"],int(obs["identity"].split("_")[-1])])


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
                if self.mode in ("noisy","learned"):
                    self.packets=c.receive(self.shear[:3],eval_rng(self.obs))
                    action=rule(self.packets) if self.mode=="noisy" else prediction(self.online_model,self.obs,self.packets)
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


def label(runs):
    if any(clean(r) for r in runs):
        return next(i for i,r in enumerate(runs) if clean(r))
    if any(p.flags(r)["strict"] for r in runs):
        return next(i for i,r in enumerate(runs) if p.flags(r)["strict"])
    def score(i):
        f=p.flags(runs[i])
        return sum(f[k] for k in ("collision","release_failure","high_load","finger_desk")),i
    return min(range(3),key=score)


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


def train(rows):
    validate(rows,"dev")
    x,y=[],[]
    labels=Counter()
    for obs,key,g in groups(rows):
        if not g[0]: continue
        target=label(g)
        labels[target]+=1
        rng=np.random.default_rng([6070,obs["seed"],int(obs["identity"].split("_")[-1])])
        for _ in range(DRAWS):
            x.append(features(obs,c.receive(g[0]["shear_N"][:3],rng)))
            y.append(target)
    x=np.asarray(x); y=np.asarray(y)
    center,scale=x.mean(0),np.maximum(x.std(0),1e-4)
    a=np.column_stack((np.ones(len(x)),(x-center)/scale))
    weights=np.zeros((a.shape[1],3))
    onehot=np.eye(3)[y]
    for _ in range(600):
        grad=a.T@(softmax(a@weights)-onehot)/len(a)
        grad[1:]+=.01*weights[1:]
        weights-=.12*grad
    return dict(features=FEATURES,center=center.tolist(),scale=scale.tolist(),weights=weights.tolist(),
                n=len(x),contexts=int(sum(labels.values())),labels={str(k):v for k,v in labels.items()},
                steps=600,l2=.01,rate=.12)


def row_metrics(run):
    q=p.flags(run)
    return dict(**q,clean=clean(run),peak_N=run["result"]["peak_finger_N"] if run else 0.,
                normal_Ns=run["normal_Ns"] if run else 0.,drive_Ns=run["drive_Ns"] if run else 0.)


def replay(obs,key,g,model):
    results=[row_metrics(r) for r in g]
    counts={m:np.zeros(3) for m in POLICIES}
    if g[0]:
        samples=g[0]["shear_N"]
        counts["ideal"][rule(samples[-3:])]=DRAWS
        rng=eval_rng(obs)
        for _ in range(DRAWS):
            packets=c.receive(samples[:3],rng)
            counts["noisy"][rule(packets)]+=1
            counts["learned"][prediction(model,obs,packets)]+=1
    else:
        for v in counts.values():v[0]=DRAWS
    return dict(identity=obs["identity"],seed=obs["seed"],physics=key,
                actions=results,policy_counts={k:v.astype(int).tolist() for k,v in counts.items()})


def describe(records):
    fixed={m:[r["actions"][i] for r in records] for i,m in enumerate(MODES)}
    out=dict(n=len(records),oracle=sum(any(x["strict"] for x in r["actions"]) for r in records),
             clean_oracle=sum(any(x["clean"] for x in r["actions"]) for r in records))
    fields=tuple(records[0]["actions"][0])
    out["fixed"]={m:{k:float(np.mean([v[k] for v in vs])) for k in fields} for m,vs in fixed.items()}
    out["pairs"]={}
    for i,j in ((0,1),(0,2),(1,2)):
        out["pairs"][MODES[i]+"_to_"+MODES[j]]={k:dict(new=sum(r["actions"][j][k] and not r["actions"][i][k] for r in records),
             removed=sum(r["actions"][i][k] and not r["actions"][j][k] for r in records))
             for k in ("strict","collision","release_failure","high_load","finger_desk")}
    out["policy"]={}
    for m in POLICIES:
        counts=np.asarray([r["policy_counts"][m] for r in records])/DRAWS
        out["policy"][m]=dict(**{k:float(np.mean([np.dot([a[k] for a in r["actions"]],v) for r,v in zip(records,counts)])) for k in fields},
                                action_rates=counts.mean(0).tolist())
    return out


def summarize(rows,split,model):
    validate(rows,split)
    rec=[replay(o,k,g,model) for o,k,g in groups(rows)]
    return dict(split=split,draws_per_case=DRAWS,all=describe(rec),
                by_physics={k:describe([r for r in rec if r["physics"]==k]) for k in PHYSICS},
                by_identity={k:describe([r for r in rec if r["identity"]==k]) for k in sorted({r["identity"] for r in rec})},
                by_seed={str(s):describe([r for r in rec if r["seed"]==s]) for s in SEEDS[split]},records=rec)


def audit(rows,model,out):
    o=next(r for r in rows if r["input"]["identity"]=="holdout_0" and r["input"]["seed"]==6070100)
    obs=o["input"]; item=p.pick.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
    e=Trial("so101",item);e.online_model=model
    result=p.run_arm(e,obs,grips=("noisy","learned"),physics=PHYSICS)
    assert result["path_hash"]==o["arms"]["so101"]["path_hash"]
    for key,runs in result["values"].items():
        expected=o["arms"]["so101"]["values"][key]
        for r in runs:
            reference=expected[TARGETS.index(r["target"])]
            # Normalize serializations before exact comparison.
            assert json.loads(json.dumps({k:v for k,v in r.items() if k not in ("mode","packets")}))=={k:v for k,v in reference.items() if k not in ("mode","packets")}
    write(out/"online-parity.json",dict(input=obs,arms={"so101":result}))


def write(path,x):
    path.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8")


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
    if not n.read:collect(n.split,n.out,n.workers)
    rows=p.cal.load(n.read or n.out)
    model=train(rows) if n.split=="dev" and not n.model else json.loads(n.model.read_text())
    if n.split=="dev":write(n.out/"model.json",model)
    write(n.out/"summary.json",summarize(rows,n.split,model))
    if n.audit:audit(rows,model,n.out)


if __name__=="__main__":
    main()
