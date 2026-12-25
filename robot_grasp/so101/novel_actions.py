"""Paired physical height/force labels and a compact pre-grasp logistic baseline."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots import novel_height_pick as pick
from robot_grasp.so101 import novel_retention as retention
from robot_grasp.vision import novel_depth_proposals as vision

DIMS={"train":((47,27,18),(53,29,19),(49,31,20),(56,33,21),(52,35,23),(58,37,27)),
      "dev":((54,28,19),(48,32,22),(55,30,18),(57,36,25))}
SEEDS={"train":tuple(range(5921000,5921004)),"dev":tuple(range(5922000,5922003))}
ACTIONS=((.013,.435),(.012,.435),(.013,.46),(.012,.46))
BASE=0
L2=.05
STEPS=2000
RATE=.15
TELEMETRY=("step","phase","solve_s","aperture_m","left_N","right_N","desk_N")
FEATURES=("bias","top","span","anisotropy","x","y","yaw","height_delta","grip_delta",
          "height_top","height_span","grip_top","grip_span","height_grip")


def items(split):
    return tuple(vision.Fixture(f"{split}_{i}","box",dims) for i,dims in enumerate(DIMS[split]))


def action_height(candidate,floor):
    return max(float(candidate["tcp_z_guess_m"]),floor)


class ActionTrial(retention.Observed):
    grip=.435

    def closing_effort(self,grip,i):
        # The inherited execution calls with stock GRIP; substitute only this instance's action.
        return super().closing_effort(self.grip,i)


def trial(e,obs,action):
    floor,grip=ACTIONS[action]
    e.grip=grip
    e.reset_observation(obs)
    base=dict(arm=e.robot,seed=obs["seed"],identity=obs["identity"],action=action,
              initial_hash=e.initial_hash,height_floor_m=floor,nominal_grip_N=grip)
    p=obs["candidate"]
    if p is None:
        return dict(**base,status="width_or_perception_reject",success=False)
    h=action_height(p,floor)
    candidate=dict(p,tcp_z_guess_m=h)
    overlaps=e.overlaps(obs["observation"]["top_m"],h)
    base.update(candidate=candidate,pick_tcp_m=h,place_release_tcp_m=h+.007,
                original_height_m=p["tcp_z_guess_m"],changed=h!=p["tcp_z_guess_m"],overlap_m=overlaps)
    if min(overlaps)<.005:
        return dict(**base,status="overlap_reject",success=False)
    paths,gate=e.plan_gate(candidate)
    base["preflight"]=gate
    if gate["status"]!="admitted":
        return dict(**base,status=gate["status"],success=False)
    return dict(**base,**e.execute(paths))


def pack(e,r):
    if r["status"]!="executed":
        return dict(result=r,trace=None)
    # Archive complete strict support evidence plus compact sensor sequence, not every 2 ms sample.
    trace=e.trace
    compact=dict(columns=TELEMETRY,phases=trace["phases"],
                 samples=[[s[0],s[1],s[2],round(s[4]+s[5],6),s[10],s[11],s[12]] for s in trace["samples"]],
                 events=trace["events"],event_columns=trace["columns"])
    return dict(result=r,trace=compact)


def run(split,out):
    contexts=[]
    out.mkdir(parents=True,exist_ok=True)
    for item in items(split):
        m=vision.scene(item)
        pick.physics(m,m.geom("desk").id,m.geom("shape").id)
        d=mj.MjData(m)
        e=ActionTrial(item)
        batch=[]
        with mj.Renderer(m,height=vision.PIXELS,width=vision.PIXELS) as renderer:
            for seed in SEEDS[split]:
                obs=pick.observed_fixture(item,seed,m,d,renderer)
                batch.append(dict(input=obs,actions=[pack(e,trial(e,obs,a)) for a in range(len(ACTIONS))]))
        integrity(batch,split,complete=False)
        (out/f"{item.key}.json.gz").write_bytes(gzip.compress(json.dumps(batch,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
        contexts.extend(batch)
        print(item.key,"complete",flush=True)
    integrity(contexts,split)
    return contexts


def integrity(contexts,split,complete=True):
    expected={(i.key,s) for i in items(split) for s in SEEDS[split]}
    keys={(c["input"]["identity"],c["input"]["seed"]) for c in contexts}
    assert len(keys)==len(contexts) and (keys==expected if complete else keys<=expected)
    for c in contexts:
        rs=[a["result"] for a in c["actions"]]
        assert [r["action"] for r in rs]==list(range(len(ACTIONS)))
        assert len({r["initial_hash"] for r in rs})==1
        for a,r in zip(c["actions"],rs):
            assert (r["identity"],r["seed"])==(c["input"]["identity"],c["input"]["seed"])
            floor,grip=ACTIONS[r["action"]]
            assert r["height_floor_m"]==floor and r["nominal_grip_N"]==grip
            if r["status"]=="executed":
                assert r["success"]==bool(r["lift"] and r["release"]["released"] and r["placement"] and not r["collision"])
                assert r["placement"]==pick.support.placement(r["settle"],r["release"]["released"])
                assert ("lift_confirmed" in a["trace"]["events"])==r["lift"]
                assert abs(r["place_release_tcp_m"]-r["pick_tcp_m"]-.007)<1e-12
            else:
                assert not r["success"] and a["trace"] is None
        # If both actions resolve to the same height and grip, they are exact duplicates.
        for old,new in ((0,1),(2,3)):
            x,y=rs[old],rs[new]
            if x.get("pick_tcp_m")==y.get("pick_tcp_m"):
                excluded={"action","height_floor_m"}
                assert {k:v for k,v in x.items() if k not in excluded}=={k:v for k,v in y.items() if k not in excluded}


def features(obs,action):
    p=obs["candidate"]
    if p is None:
        return None
    o=obs["observation"]
    floor,grip=ACTIONS[action]
    top=(o["top_m"]-.022)/.005
    span=(p["raw_span_m"]-.032)/.005
    an=(o["anisotropy"]-2.)/2.
    x,y=np.asarray(p["xy_m"])-np.asarray(vision.CAM[:2])
    h=(action_height(p,floor)-action_height(p,ACTIONS[BASE][0]))/.001
    g=(grip-ACTIONS[BASE][1])/.025
    return np.array([1.,top,span,an,x/.01,y/.01,p["yaw_deg"]/90.,h,g,
                     h*top,h*span,g*top,g*span,h*g],dtype=float)


def sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x,-60,60)))


def training_rows(contexts):
    xs,ys,weights=[],[],[]
    for c in contexts:
        unique={}
        obs=c["input"]
        for a in range(len(ACTIONS)):
            f=features(obs,a)
            if f is None:
                continue
            key=(action_height(obs["candidate"],ACTIONS[a][0]),ACTIONS[a][1])
            r=c["actions"][a]["result"]
            unique.setdefault(key,(f,[int(r["success"]),int(r.get("collision",False))]))
        for f,y in unique.values():
            xs.append(f);ys.append(y);weights.append(1./len(unique))
    return np.asarray(xs),np.asarray(ys),np.asarray(weights)


def fit(contexts):
    x,y,w=training_rows(contexts)
    assert len(x)>0
    w=w/w.sum()
    coef=np.zeros((len(FEATURES),2))
    for _ in range(STEPS):
        penalty=coef.copy();penalty[0]=0.
        grad=x.T@((sigmoid(x@coef)-y)*w[:,None])+L2*penalty
        coef-=RATE*grad
    return dict(features=FEATURES,outputs=("strict_success","collision"),l2=L2,steps=STEPS,rate=RATE,
                effective_rows=len(x),training_contexts=len(contexts),coef=coef.tolist())


def probabilities(obs,model):
    if obs["candidate"] is None:
        return None
    x=np.stack([features(obs,a) for a in range(len(ACTIONS))])
    return sigmoid(x@np.asarray(model["coef"]))


def selected(obs,model):
    pred=probabilities(obs,model)
    return BASE if pred is None else int(np.argmax(pred[:,0]-pred[:,1]))


def best_fixed(contexts):
    return max(range(len(ACTIONS)),key=lambda a:(sum(c["actions"][a]["result"]["success"] for c in contexts),
                -sum(c["actions"][a]["result"].get("collision",False) for c in contexts),-a))


def metrics(rs):
    ex=[r for r in rs if r["status"]=="executed"]
    return dict(n=len(rs),strict=sum(r["success"] for r in rs),
                statuses=dict(Counter(r["status"] for r in rs)),
                lift=sum(r["lift"] for r in ex),release=sum(r["release"]["released"] for r in ex),
                placement=sum(r["placement"] for r in ex),collision=sum(r["collision"] for r in ex),
                peak_N=max((r["peak_finger_N"] for r in ex),default=None))


def summary(contexts,model,fixed):
    def rows(choices):
        return [c["actions"][a]["result"] for c,a in zip(contexts,choices)]
    def chronology(choices):
        traces=[c["actions"][a]["trace"] for c,a in zip(contexts,choices)]
        ex=[t for t in traces if t is not None]
        return dict(loss=sum("loss_confirmed" in t["events"] for t in ex),
                    support_before_release=sum("support_before_release" in t["events"] for t in ex),
                    support_after_loss=sum("support_after_loss_confirmation" in t["events"] for t in ex),
                    mutual=sum("first_mutual" in t["events"] for t in ex),
                    simulated_duration_s=sum(t["samples"][-1][2]+pick.bench.DT for t in ex))
    def paired(rs,ref):
        return dict(rescued=sum(r["success"] and not b["success"] for r,b in zip(rs,ref)),
                    regressed=sum(b["success"] and not r["success"] for r,b in zip(rs,ref)),
                    new_collision=sum(r.get("collision",False) and not b.get("collision",False) for r,b in zip(rs,ref)),
                    removed_collision=sum(b.get("collision",False) and not r.get("collision",False) for r,b in zip(rs,ref)))
    choices=[selected(c["input"],model) for c in contexts]
    fixed_rows=rows([fixed]*len(contexts))
    base_rows=rows([BASE]*len(contexts))
    chosen=rows(choices)
    probs=[probabilities(c["input"],model) for c in contexts]
    by_id={}
    for i in sorted({c["input"]["identity"] for c in contexts}):
        take=[j for j,c in enumerate(contexts) if c["input"]["identity"]==i]
        by_id[i]={str(a):metrics([contexts[j]["actions"][a]["result"] for j in take]) for a in range(len(ACTIONS))}
        by_id[i]["selected"]=metrics([chosen[j] for j in take])
    out=dict(n=len(contexts),actions={str(a):dict(**metrics(rows([a]*len(contexts))), **chronology([a]*len(contexts))) for a in range(len(ACTIONS))},
             actions_vs_baseline={str(a):paired(rows([a]*len(contexts)),base_rows) for a in range(len(ACTIONS))},
             best_fixed_train=fixed,selected=dict(**metrics(chosen),**chronology(choices)),selected_counts=dict(Counter(choices)),
             selected_vs_baseline=paired(chosen,base_rows),selected_vs_fixed=paired(chosen,fixed_rows),
             grid_ceiling=sum(any(a["result"]["success"] for a in c["actions"]) for c in contexts),
             height_collapsed=sum(c["input"]["candidate"] is not None and
                   action_height(c["input"]["candidate"],.013)==action_height(c["input"]["candidate"],.012) for c in contexts),
             by_identity=by_id,
             decisions=[dict(identity=c["input"]["identity"],seed=c["input"]["seed"],action=a,
                 probabilities=None if p is None else p.tolist(),success=r["success"],
                 collision=r.get("collision",False),status=r["status"]) for c,a,p,r in zip(contexts,choices,probs,chosen)])
    xx,yy,ww=training_rows(contexts)
    if len(xx):
        yp=sigmoid(xx@np.asarray(model["coef"]))
        out["brier_weighted"]=(np.sum(ww[:,None]*(yp-yy)**2,axis=0)/ww.sum()).tolist()
    return out


def load(path,split):
    rows=[c for f in sorted(path.glob(f"{split}_*.json.gz")) for c in json.loads(gzip.decompress(f.read_bytes()))]
    integrity(rows,split)
    return rows


def dump(p,value):
    p.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("train","dev"))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--fit-from",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.split:
        run(a.split,a.out)
    elif a.fit_from:
        train=load(a.fit_from/"train","train")
        dev=load(a.fit_from/"dev","dev")
        model=fit(train)
        fixed=best_fixed(train)
        dump(a.out/"model.json",model)
        dump(a.out/"summary.json",dict(train=summary(train,model,fixed),dev=summary(dev,model,fixed)))
    else:
        p.error("--split or --fit-from required")


if __name__=="__main__":
    main()
