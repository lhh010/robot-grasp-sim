"""Frozen quintic lift and actual delayed post-loss stop/open, paired by scene."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import novel_transport as tr

ex = tr.ex
DIMS = {"dev": ((56,23,18),(52,25,20),(59,27,21),(64,33,23)),
        "holdout": ((53,24,18),(50,26,19),(61,28,20),(65,31,23),(68,35,26))}
SEEDS = {"dev": tuple(range(5981000,5981004)), "holdout": tuple(range(5980100,5980112))}
GROUPS = (("baseline","nominal"),("quintic","nominal"),("quintic","stress"))
MODES = tuple(f"{p}_{c}_{m}" for p,c in GROUPS for m in ("shadow","both"))


def quintic(t):
    t = np.asarray(t)
    return t*t*t*(10-15*t+6*t*t)


class CombinedTrial(tr.TransportTrial):
    profile = "baseline"

    def plan(self):
        return ex.a.ActionTrial.plan(self, lift_progress=None if self.profile=="baseline" else quintic)

    def execute(self, paths):
        self.pre_lift = hashlib.sha256()
        self.pre_lift_complete = False
        self.paths = {phase: dict(steps=len(q)-1,sha256=hashlib.sha256(
            np.asarray(q,dtype="<f8").tobytes()).hexdigest()) for phase,q in paths}
        result = super().execute(paths)
        self.audit = dict(paths=self.paths,pre_lift_prefix=self.pre_lift.hexdigest(),
                          pre_lift_complete=self.pre_lift_complete)
        return result

    def contact_sample(self, phase):
        f,desk,bad = super().contact_sample(phase)
        if phase in ("approach","lower","close"):
            self.pre_lift.update(bytes.fromhex(ex.pick.support.state_digest(self.d.qpos,self.d.qvel,self.d.ctrl)))
        elif phase=="lift":
            self.pre_lift_complete=True
        return f,desk,bad


def fixtures(split):
    return tuple(ex.vision.Fixture(f"{split}_{i}","box",dims) for i,dims in enumerate(DIMS[split]))


def run_one(e,obs,p,c,m):
    e.profile,e.condition,e.mode=p,c,m
    x=tr.pack(e,ex.a.trial(e,obs,ex.ACTION))
    x["audit"]=e.audit if x["result"]["status"]=="executed" else None
    return x


def pair_check(b,x,condition):
    br,r=b["result"],x["result"]
    assert r["initial_hash"]==br["initial_hash"] and r["status"]==br["status"]
    assert x["audit"]==b["audit"]
    if r["status"]!="executed":
        assert x==b and not r["success"]
        return
    phase,delay,drop=tr.CONDITIONS[condition]
    if b["exit"]["aborted"] or x["exit"]["aborted"] != (x["exit"]["trigger"] is not None):
        raise ValueError("exit mode does not match trigger")
    for y in (b,x):
        result=y["result"]
        placed=ex.pick.support.placement(result["settle"],result["release"]["released"])
        nominal=bool(result["lift"] and result["release"]["released"] and placed and not result["collision"])
        if (result["placement"]!=placed or result["nominal_success"]!=nominal
                or result["success"]!=(nominal and not y["exit"]["aborted"])):
            raise ValueError("inconsistent placement or exit score")
    assert x["exit"]["trigger"]==b["exit"]["trigger"]
    assert x["exit"]["horizon_steps"]==b["exit"]["horizon_steps"]
    if not x["exit"]["aborted"]:
        assert x==b
    else:
        t=x["exit"]["trigger"]
        assert t and not r["success"] and x["exit"]["first_changed_step"]>=t["command_step"]
        assert t["command_step"]==t["sample_step"]+1+delay
        assert [p for p in b["packets"] if p[2]<=t["command_step"]]==[p for p in x["packets"] if p[2]<=t["command_step"]]
    for y in (b,x):
        tr.check_packets(y["packets"],y["exit"]["horizon_steps"],phase,delay,drop)


def validate(rows,split,indices=None):
    if indices is None: indices=range(len(DIMS[split]))
    expected={(fixtures(split)[i].key,s):DIMS[split][i] for i in indices for s in SEEDS[split]}
    assert len(rows)==len(expected) and {(r["input"]["identity"],r["input"]["seed"]) for r in rows}==set(expected)
    for row in rows:
        obs,v=row["input"],row["values"]
        assert tuple(obs["dimensions_mm"])==expected[(obs["identity"],obs["seed"])]
        assert set(v)==set(MODES)
        assert len({x["result"]["initial_hash"] for x in v.values()})==1
        for x in v.values():
            r=x["result"]
            assert (r["identity"],r["seed"])==(obs["identity"],obs["seed"])
            assert r["action"]==ex.ACTION and r["nominal_grip_N"]==.46
        for p,c in GROUPS:
            pair_check(v[f"{p}_{c}_shadow"],v[f"{p}_{c}_both"],c)
        b,q,s=(v[k] for k in ("baseline_nominal_shadow","quintic_nominal_shadow","quintic_stress_shadow"))
        assert q["result"]==s["result"] and q["trace"]==s["trace"] and q["audit"]==s["audit"]
        assert b["result"]["status"]==q["result"]["status"]
        if b["audit"] is not None:
            assert b["audit"]["pre_lift_prefix"]==q["audit"]["pre_lift_prefix"]
            assert b["audit"]["pre_lift_complete"] and q["audit"]["pre_lift_complete"]
            old,new=b["audit"]["paths"],q["audit"]["paths"]
            assert set(old)==set(new)
            assert all(old[k]==new[k] for k in old if k!="lift")
            assert old["lift"]["steps"]==new["lift"]["steps"]


def dump(path,obj):
    path.write_bytes(gzip.compress(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))


def run(split,indices,out):
    out.mkdir(parents=True,exist_ok=True)
    for i in indices:
        item=fixtures(split)[i]
        m=ex.vision.scene(item)
        ex.pick.physics(m,m.geom("desk").id,m.geom("shape").id)
        d=mj.MjData(m); e=CombinedTrial(item); rows=[]
        with mj.Renderer(m,height=ex.vision.PIXELS,width=ex.vision.PIXELS) as renderer:
            for seed in SEEDS[split]:
                obs=ex.pick.observed_fixture(item,seed,m,d,renderer)
                values={f"{p}_{c}_{mode}":run_one(e,obs,p,c,mode) for p,c in GROUPS for mode in ("shadow","both")}
                rows.append(dict(input=obs,values=values))
                print(split,item.key,seed,"complete",flush=True)
        validate(rows,split,(i,))
        for j in range(0,len(rows),2):
            dump(out/f"{item.key}-{j:02}.json.gz",rows[j:j+2])


def compare(rows,old,new):
    return ex.compare([dict(values={"shadow":r["values"][old],"both":r["values"][new]}) for r in rows],"both")


def describe(rows):
    out=dict(n=len(rows),totals={k:ex.metric([r["values"][k] for r in rows]) for k in MODES})
    out["groups"]={}
    for p,c in GROUPS:
        b,x=f"{p}_{c}_shadow",f"{p}_{c}_both"
        v=[r["values"][b] for r in rows]
        out["groups"][f"{p}_{c}"]=dict(comparison=compare(rows,b,x),
              timing=dict(Counter(tr.timing(z)["classification"] for z in v)),
              dropped=sum(sum(p[6]=="dropped" for p in z["packets"] or []) for z in v),
              sampled=sum(len(z["packets"] or []) for z in v))
    out["quintic_vs_baseline"]={mode:compare(rows,"baseline_nominal_shadow",f"quintic_nominal_{mode}") for mode in ("shadow","both")}
    return out


def summarize(rows,split):
    validate(rows,split)
    return dict(**describe(rows),split=split,
        by_identity={i.key:describe([r for r in rows if r["input"]["identity"]==i.key]) for i in fixtures(split)},
        by_seed={str(s):describe([r for r in rows if r["input"]["seed"]==s]) for s in SEEDS[split]},
        chronology=[dict(identity=r["input"]["identity"],seed=r["input"]["seed"],
                         **{f"{p}_{c}":tr.timing(r["values"][f"{p}_{c}_shadow"]) for p,c in GROUPS}) for r in rows])


def normalized(x):
    return json.loads(json.dumps(x,allow_nan=False))


def historical(path,out,same_runtime=False):
    row=next(r for r in json.loads(gzip.decompress(path.read_bytes())) if r["input"]["seed"]==5970108)
    obs=row["input"]
    item=ex.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
    e=CombinedTrial(item)
    values={}
    for p in ("baseline","quintic"):
        b=run_one(e,obs,p,"nominal","shadow")
        x=run_one(e,obs,p,"nominal","both")
        pair_check(b,x,"nominal")
        prior=row["values"][p]
        if same_runtime:
            from robot_grasp.so101 import novel_lift_profile as profile
            trial=profile.ProfileTrial(item)
            trial.mode=p
            pair=profile.h.heights(obs["candidate"])["baseline"]
            local=profile.h.pack(trial,profile.h.trial(trial,obs,pair))
            for key in ("status","success","collision","lift","placement"):
                if local["result"][key]!=prior["result"][key]:
                    raise ValueError(f"historical outcome changed: {p} {key}")
            if local["result"]["release"]["released"]!=prior["result"]["release"]["released"]:
                raise ValueError("historical release changed")
            prior=normalized(local)
        common=set(b["result"])&set(prior["result"])
        assert {k:normalized(b["result"][k]) for k in common}=={k:prior["result"][k] for k in common}
        assert normalized(b["trace"])==prior["trace"]
        assert b["audit"]["paths"]=={k:{j:v[j] for j in ("steps","sha256")} for k,v in prior["audit"]["paths"].items()}
        assert b["audit"]["pre_lift_prefix"]==prior["audit"]["pre_lift_prefix"]
        if p=="quintic":
            assert b["exit"]["trigger"]["command_step"]==3201
        values[p+"_shadow"],values[p+"_both"]=b,x
    out.mkdir(parents=True,exist_ok=True)
    dump(out/"historical.json.gz",dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),input=obs,values=values,
                                      reference="local v0.86 rerun" if same_runtime else "v0.86 archive",
                                      parity="common result, entire compact trace, paths, pre-lift state"))
    print("historical parity passed",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=tuple(DIMS))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--indices",type=int,nargs="+")
    p.add_argument("--read",type=Path)
    p.add_argument("--historical",type=Path)
    p.add_argument("--same-runtime",action="store_true",help="rerun the v0.86 reference for historical trajectory parity")
    n=p.parse_args()
    if n.same_runtime and not n.historical:
        p.error("--same-runtime requires --historical")
    if n.historical:
        historical(n.historical,n.out,n.same_runtime)
    elif n.read:
        n.out.mkdir(parents=True,exist_ok=True)
        (n.out/"summary.json").write_text(json.dumps(summarize(ex.load(n.read),n.split),sort_keys=True,indent=2)+"\n")
    else:
        run(n.split,n.indices if n.indices is not None else range(len(DIMS[n.split])),n.out)


if __name__=="__main__":
    main()
