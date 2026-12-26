"""Independent physical holdout for the frozen v0.80 SO-101 score model."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import novel_actions as actions
from robot_grasp.robots import novel_height_pick as pick
from robot_grasp.vision import novel_depth_proposals as vision

DIMS=((50,26,18),(44,29,20),(60,31,17),(52,34,22),(63,39,26))
SEEDS=tuple(range(5920100,5920112))
POLICIES=("baseline","fixed","learned")
MODEL_BLOB="6776b9fd7f07f0c3ab87004cfc77055711c06974"
MODEL=Path("experiments/so101_novel_frozen/frozen_model.json")
FIXED=3


def load_model(path=MODEL):
    raw=path.read_bytes()
    blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    if blob!=MODEL_BLOB:
        raise ValueError("frozen v0.80 weight mismatch")
    model=json.loads(raw)
    assert tuple(model["features"])==actions.FEATURES
    assert np.asarray(model["coef"]).shape==(len(actions.FEATURES),2)
    return model


def fixtures():
    return tuple(vision.Fixture(f"held_{i}","box",dims) for i,dims in enumerate(DIMS))


def effective(obs,a):
    if obs["candidate"] is None:
        return ("no_candidate",)
    floor,grip=actions.ACTIONS[a]
    return (actions.action_height(obs["candidate"],floor),grip)


def decision(obs,model):
    p=actions.probabilities(obs,model)
    assigned=(actions.BASE,FIXED,actions.selected(obs,model))
    keys={}
    roles={}
    for role,a in zip(POLICIES,assigned):
        key=effective(obs,a)
        representative=keys.setdefault(key,a)
        roles[role]=dict(action=a,executed_as=representative,effective=list(key))
    return dict(roles=roles,probabilities=None if p is None else p.tolist())


def run_one(e,obs,model):
    # Snapshot choices before constructing any physical outcome.
    plan=decision(obs,model)
    outcomes={}
    for role in POLICIES:
        a=plan["roles"][role]["executed_as"]
        if str(a) not in outcomes:
            outcomes[str(a)]=actions.pack(e,actions.trial(e,obs,a))
    return dict(input=obs,decision=plan,outcomes=outcomes)


def run(indices,model,out):
    out.mkdir(parents=True,exist_ok=True)
    for index in indices:
        item=fixtures()[index]
        m=vision.scene(item)
        pick.physics(m,m.geom("desk").id,m.geom("shape").id)
        d=mj.MjData(m)
        e=actions.ActionTrial(item)
        rows=[]
        with mj.Renderer(m,height=vision.PIXELS,width=vision.PIXELS) as renderer:
            for seed in SEEDS:
                obs=pick.observed_fixture(item,seed,m,d,renderer)
                rows.append(run_one(e,obs,model))
        integrity(rows,model,indices=(index,))
        (out/f"{item.key}.json.gz").write_bytes(gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
        print(item.key,"complete",flush=True)


def verify_decision(saved, expected):
    # Only the sigmoid output can vary by a few ULPs across platforms.
    if saved.keys()!=expected.keys() or saved["roles"]!=expected["roles"]:
        raise ValueError("frozen action mismatch")
    a,b=saved["probabilities"],expected["probabilities"]
    if a is None or b is None:
        if a is not b:
            raise ValueError("missing probabilities")
        return
    x,y=np.asarray(a),np.asarray(b)
    if (x.shape!=y.shape or x.dtype.kind!="f" or np.any((x<0)|(x>1))
            or not np.allclose(x,y,atol=1e-15,rtol=0)):
        raise ValueError("frozen probability mismatch")


def integrity(rows,model,indices=range(len(DIMS))):
    expected={(fixtures()[i].key,s) for i in indices for s in SEEDS}
    assert len(rows)==len(expected)
    assert {(r["input"]["identity"],r["input"]["seed"]) for r in rows}==expected
    for row in rows:
        o=row["input"]
        verify_decision(row["decision"],decision(o,model))
        assert tuple(o["dimensions_mm"])==DIMS[int(o["identity"].split("_")[-1])]
        reps={str(v["executed_as"]) for v in row["decision"]["roles"].values()}
        assert set(row["outcomes"])==reps
        assert len({a["result"]["initial_hash"] for a in row["outcomes"].values()})==1
        for key,a in row["outcomes"].items():
            r=a["result"]
            assert r["action"]==int(key)
            assert (r["identity"],r["seed"])==(o["identity"],o["seed"])
            if r["status"]=="executed":
                assert r["success"]==bool(r["lift"] and r["release"]["released"] and r["placement"] and not r["collision"])
                assert r["placement"]==pick.support.placement(r["settle"],r["release"]["released"])
                assert ("lift_confirmed" in a["trace"]["events"])==r["lift"]
                assert abs(r["place_release_tcp_m"]-r["pick_tcp_m"]-.007)<1e-12
            else:
                assert not r["success"] and a["trace"] is None


def outcome(row,role):
    return row["outcomes"][str(row["decision"]["roles"][role]["executed_as"])]


def group(rows,role):
    rs=[outcome(r,role) for r in rows]
    base=actions.metrics([x["result"] for x in rs])
    traces=[x["trace"] for x in rs if x["trace"] is not None]
    base.update(loss=sum("loss_confirmed" in t["events"] for t in traces),
                support_before_release=sum("support_before_release" in t["events"] for t in traces),
                support_after_loss=sum("support_after_loss_confirmation" in t["events"] for t in traces),
                mutual=sum("first_mutual" in t["events"] for t in traces),
                duration_s=sum(t["samples"][-1][2]+pick.bench.DT for t in traces))
    return base


def paired(rows,a,b):
    pairs=[(outcome(r,a)["result"],outcome(r,b)["result"]) for r in rows]
    by_seed={s:0 for s in SEEDS}
    for row,(x,y) in zip(rows,pairs):
        by_seed[row["input"]["seed"]]+=int(x["success"])-int(y["success"])
    delta=np.array(list(by_seed.values()))/len(DIMS)
    rng=np.random.default_rng(59281)
    samples=delta[rng.integers(0,len(SEEDS),size=(10000,len(SEEDS)))].mean(axis=1)
    return dict(rescued=sum(x["success"] and not y["success"] for x,y in pairs),
                regressed=sum(y["success"] and not x["success"] for x,y in pairs),
                new_collision=sum(x.get("collision",False) and not y.get("collision",False) for x,y in pairs),
                removed_collision=sum(y.get("collision",False) and not x.get("collision",False) for x,y in pairs),
                net_by_seed=by_seed,delta_pct=float(delta.mean()*100),
                block_95_pct=(np.quantile(samples,[.025,.975])*100).tolist())


def summarize(rows,model):
    integrity(rows,model)
    preds=[];truth=[]
    for r in rows:
        p=r["decision"]["probabilities"]
        if p is not None:
            for a,x in r["outcomes"].items():
                q=x["result"]
                preds.append(p[int(a)])
                truth.append([q["success"],q.get("collision",False)])
    by_id={i.key:{role:group([r for r in rows if r["input"]["identity"]==i.key],role) for role in POLICIES} for i in fixtures()}
    return dict(n=len(rows),model_blob=MODEL_BLOB,assigned_lanes=len(rows)*len(POLICIES),
                unique_outcomes=sum(len(r["outcomes"]) for r in rows),
                actual_executions=sum(x["result"]["status"]=="executed" for r in rows for x in r["outcomes"].values()),
                learned_nominal=Counter(str(r["decision"]["roles"]["learned"]["action"]) for r in rows),
                learned_same_as_fixed=sum(r["decision"]["roles"]["learned"]["effective"]==r["decision"]["roles"]["fixed"]["effective"] for r in rows),
                total={role:group(rows,role) for role in POLICIES},by_identity=by_id,
                fixed_vs_baseline=paired(rows,"fixed","baseline"),learned_vs_baseline=paired(rows,"learned","baseline"),
                learned_vs_fixed=paired(rows,"learned","fixed"),brier_tested_actions=None if not preds else
                    np.mean((np.asarray(preds)-np.asarray(truth))**2,axis=0).tolist())


def load_rows(path):
    return [r for f in sorted(path.glob("held_*.json.gz")) for r in json.loads(gzip.decompress(f.read_bytes()))]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=MODEL)
    p.add_argument("--out",type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--indices",nargs="+",type=int)
    mode.add_argument("--read",type=Path)
    a=p.parse_args()
    model=load_model(a.model)
    if a.read:
        a.out.mkdir(parents=True,exist_ok=True)
        s=summarize(load_rows(a.read),model)
        (a.out/"summary.json").write_text(json.dumps(s,sort_keys=True,indent=2)+"\n")
    else:
        assert len(a.indices)==len(set(a.indices)) and all(0<=i<len(DIMS) for i in a.indices)
        run(a.indices,model,a.out)


if __name__=="__main__":
    main()
