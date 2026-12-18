"""Paired evaluation, with no retry after the first physical execution."""
import json
from collections import Counter
import numpy as np
from robot_grasp.mug.mug_benchmark import TEST
from robot_grasp.mug.mug_rollouts import ROOT, batch, sample
from robot_grasp.mug.mug_thread import Threading, STOCK, POSES, attempt
from robot_grasp.mug.mug_ppo import features, probabilities


def order(obs,tool,fixed):
    with np.load(ROOT/("pin.npz" if tool else "stock.npz")) as w:
        if not np.array_equal(w["poses"],POSES) or bool(w["tool"])!=tool:
            raise ValueError("policy and gripper configuration mismatch")
        mask = np.ones(len(POSES),bool) if tool else np.isin(np.arange(len(POSES)),STOCK)
        x = features([*obs[0],*obs[1:]])
        indices = w["fixed"] if fixed else np.argsort(-probabilities(x,w,mask))
        return [int(i) for i in indices if mask[i]]


def evaluate(job):
    seed,scale = job
    _,obs = sample(seed,scale)
    rows = []
    for tool in (False,True):
        env = Threading(scale,tool)
        cache = {}
        for fixed in (False,True):
            rejected = []
            for i in order(obs,tool,fixed):
                if i not in cache:
                    cache[i] = attempt(env,seed,obs,POSES[i])
                result = cache[i]
                if result["reason"] not in ("blocked","IK"):
                    break
                rejected.append([i,result["stage"]])
            else:
                i = None
            policy = ("pin" if tool else "stock")+("_fixed" if fixed else "_ppo")
            rows.append(dict(seed=seed,scale=scale,policy=policy,action=i,rejected=rejected,
                             obs=[*obs[0].tolist(),float(obs[1]),obs[2]],**result))
    print(seed,[(r["action"],r["reason"]) for r in rows],flush=True)
    return rows


def summarize():
    old = json.loads((ROOT.parent/"directional/results.json").read_text())
    rows = [json.loads(s) for s in (ROOT/"test.jsonl").read_text().splitlines()]
    summary = {}
    for name in ("auto","handle","bridge","stock_fixed","stock_ppo","pin_fixed","pin_ppo"):
        g = [r for r in rows+old if r["policy"]==name]
        if [(r["seed"],r["scale"]) for r in g]!=TEST:
            raise ValueError("unpaired results")
        summary[name] = dict(success=sum(r["success"] for r in g),
            new16=sum(r["success"] for r in g[8:]),
            reasons=dict(Counter(r["reason"] for r in g)),
            seconds=round(sum(r["duration"] for r in g)/len(g),3))
        if name.startswith(("pin","stock")):
            summary[name].update(approach_contact=sum(r["hit"] for r in g),
                candidates_rejected=sum(len(r["rejected"]) for r in g),
                actions=dict(Counter(str(r["action"]) for r in g)),
                **{k:sum(r[k] for r in g) for k in ("through","raised","loaded")},
                inserted_pass=sum(r["success"] and r["raised"] for r in g),
                loaded_pass=sum(r["success"] and r["loaded"] for r in g))
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


if __name__=="__main__":
    batch(evaluate,TEST,"test.jsonl")
    print(summarize())
