"""Alpha.68: frozen paired-load classifier under bounded common downward bias."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import load_fusion as f, load_discriminant as d

ROOT=Path("experiments/common_bias")
MODEL=d.ROOT/"model.json"
MODEL_SHA="de6b000cf6fe30798ae6658c219ffbb3a97a347db1187db83c6f43b41d04455e"
SEEDS={"dev":range(9251000,9251004),"holdout":range(9250100,9250112)}
OBJECTS={"dev":(("box",38,44),("box",49,54),("cylinder",46,52)),
         "holdout":(("box",34,41),("box",44,50),("box",53,60),("cylinder",41,47),("cylinder",50,56))}
STREAMS=f.STREAMS+("post6","post12","accel_plus")
RULES=("fixed","learned","guard","guard_temporal")
PRIMARY="guard"
BOUND_G=6.
TREND_G=3.
MS=240


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in f.j.old.MASSES for mu in f.j.old.SURFACES[split]]


def model():
    if hashlib.sha256(MODEL.read_bytes()).hexdigest()!=MODEL_SHA:
        raise ValueError("frozen alpha.67 model changed")
    z=json.loads(MODEL.read_bytes())
    if not (np.array(z["weight"])[[0,2]]>0).all() or not (np.array(z["weight"])[[1,3]]<0).all():
        raise ValueError("score sign changed")
    return z


def bound_score(m,x,bound=BOUND_G):
    """Conditional score envelope: medians at most bound g above observation, true MAD >=0."""
    vec=np.asarray(x,dtype=float)
    if vec.shape!=(4,) or not np.isfinite(vec).all() or (vec[[1,3]]<0).any() or bound<0:
        raise ValueError("invalid features or bias bound")
    if not (np.asarray(m["weight"])[[0,2]]>0).all() or not (np.asarray(m["weight"])[[1,3]]<0).all():
        raise ValueError("invalid monotonicity")
    upper=vec.copy()
    upper[[0,2]]+=bound
    upper[[1,3]]=0.
    return d.score(m,upper)


def source(row,stream):
    if stream not in ("post6","post12","accel_plus"):
        return f.source(row,stream)
    samples,keep=f.source(row,"stress")
    changed={}
    for i,(step,phase,tau,jac,acc,pads) in samples.items():
        if phase=="lift":
            if stream=="accel_plus":
                acc=acc+.75
            else:
                kg=(6. if stream=="post6" else 12.)/1000
                # Exact synthetic mass-equivalent offset after all reference packets.
                # Fault depends only on the causal sensor denominator and Jacobian, not truth.
                delta=kg*(9.81+acc)
                tau=tau-delta*jac
                pads=pads-.5*delta
        changed[i]=(step,phase,tau,jac,acc,pads)
    return changed,keep


def reference_witness(data,plan):
    lower=plan["lower"]
    ref=[x for x in data if x[1]=="lower" and lower-500<x[0]<=lower]
    early=[x for x in ref if x[0]<=lower-250]
    late=[x for x in ref if x[0]>lower-250]
    digest=hashlib.sha256(json.dumps([[x[0],x[1],x[2].tolist(),x[3].tolist(),float(x[4]),
                      x[5].tolist()] for x in ref],allow_nan=False,separators=(",",":")).encode()).hexdigest()
    z=dict(n=len(ref),early=len(early),late=len(late),digest=digest,joint_delta_g=None,
           pad_delta_g=None,alarm=None,reason="missing_split")
    if min(len(early),len(late))<8:
        return z
    jac=late[-1][3]
    if jac@jac < .15**2:
        return dict(z,reason="weak_jacobian")
    # Only a disjoint temporal zero-load witness, not an independent sensor.
    delta=np.median([x[2] for x in late],axis=0)-np.median([x[2] for x in early],axis=0)
    joint=1000*f.j.apparent(delta,jac)
    pads=1000*float(np.sum(np.median([x[5] for x in late],axis=0)-
                          np.median([x[5] for x in early],axis=0)))/9.81
    return dict(z,joint_delta_g=joint,pad_delta_g=pads,alarm=bool(joint<-TREND_G and pads<-TREND_G),
                reason="valid")


def decide(m,obs,witness):
    base=d.decide(m,obs)
    x=base["features"]
    upper=None if x is None else bound_score(m,x)
    if upper is None:
        guard,reason=None,"invalid_pair"
    elif upper<m["threshold"]:
        guard,reason=True,"light"
    elif base["learned"]:
        guard,reason=None,"bias_uncertainty"
    else:
        guard,reason=False,"heavy"
    temporal=guard
    if witness["alarm"] is None or witness["alarm"]:
        temporal=None
    return dict(**base,upper_score=upper,guard=guard,guard_reason=reason,guard_temporal=temporal,
                witness=witness)


def evaluate(row,stream,m):
    plan=row.get("plan")
    invalid=dict.fromkeys(f.RULES)
    if row.get("gate")!="admitted":
        return decide(m,invalid,dict(alarm=None,reason="admission"))
    deadline=plan["close"]+MS//2
    end=min(x for x in (row["abort"],row["early_open"],plan["lift"]) if x is not None)
    if deadline+1>=end:
        return decide(m,invalid,dict(alarm=None,reason="cutoff"))
    samples,keep=source(row,stream)
    data,arrivals,_=f.r.recover(samples,keep,3,deadline)
    if any(v>deadline+1 for v in arrivals.values()):
        raise ValueError("future packet")
    if any(x[0]+21>deadline+1 for x in data):
        raise ValueError("future source")
    obs=f.score(data,plan,deadline)
    if stream in f.STREAMS and obs!=f.evaluate(row,stream)[str(MS)]:
        raise ValueError("inherited baseline mismatch")
    result=decide(m,obs,reference_witness(data,plan))
    result.update(deadline=deadline,cutoff=end,arrived=len(data),load_n=obs["n"],
                  remaining_ms=2*(end-deadline),latest_arrival=max(arrivals.values(),default=None))
    return result


def stats(cases,stream,mode):
    pairs=[(x["args"][-2],x[stream][mode]) for x in cases]
    return dict(light=sum(m==135 and v is True for m,v in pairs),
                heavy_as_light=sum(m==155 and v is True for m,v in pairs),
                missing=sum(v is None for _,v in pairs))


def gate(summary):
    n=summary["n"]
    if summary["physics"]["strict"]!=n:return False
    z=summary["totals"]
    for s in ("nominal","stress","drift","shared_drift","post6"):
        v=z[s][PRIMARY]
        if v["heavy_as_light"]:return False
        minimum=n/(4 if s in ("nominal","stress") else 8)
        if v["light"]<minimum:return False
    return all(z[s][PRIMARY]["missing"]==n for s in ("missing","contaminated"))


def audit_pairs(cases,m):
    out={}
    for stream in ("shared_drift","post6","post12","accel_plus"):
        delta=[];ref_matches=0;above=0;envelope_violations=0
        ref_eligible=0
        for row in cases:
            base,other=row["stress"],row[stream]
            if "digest" in base["witness"] and "digest" in other["witness"]:
                ref_eligible+=1
                same=base["witness"]==other["witness"]
                ref_matches+=same
                if stream!="shared_drift" and not same:
                    raise ValueError("post-reference fault changed reference")
            if base["features"] is None or other["features"] is None:continue
            x=np.asarray(base["features"])-np.asarray(other["features"])
            delta.append(x.tolist())
            above+=other["upper_score"]+1e-10>=base["score"]
            envelope_violations+=bool((x[[0,2]]>BOUND_G+1e-8).any())
            if stream in ("post6","post12"):
                expected=6. if stream=="post6" else 12.
                if not np.allclose(x,[expected,0.,expected,0.],atol=1e-8,rtol=0.):
                    raise ValueError("mass-offset pair mismatch")
                if stream=="post6" and other["upper_score"]+1e-10<base["score"]:
                    raise ValueError("conditional score envelope failed")
        a=np.asarray(delta)
        out[stream]=dict(paired=len(delta),reference_pairs=ref_eligible,identical_reference=ref_matches,
                         reference_match_only_diagnostic=True,upper_covers_stress_score=int(above),
                         median_bound_violations=envelope_violations,
                         median_delta_g=np.median(a,axis=0).tolist() if len(a) else None,
                         min_delta_g=np.min(a,axis=0).tolist() if len(a) else None,
                         max_delta_g=np.max(a,axis=0).tolist() if len(a) else None)
    return out


def analyze(rows,split,m):
    if [tuple(x["args"]) for x in rows]!=jobs(split):raise ValueError("cohort drift")
    for left,right in zip(rows[::2],rows[1::2],strict=True):
        if any(left.get(k)!=right.get(k) for k in ("status","frames","candidate","gate","path_hash")):
            raise ValueError("surface changed plan")
    cases=[dict(args=r["args"],**{s:evaluate(r,s,m) for s in STREAMS}) for r in rows]
    physics={k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
             for k in ("success","strict","alarm","collision","high","released")}
    totals={s:{mode:stats(cases,s,mode) for mode in RULES} for s in STREAMS}
    for s in STREAMS:
        totals[s]["reasons"]=dict(Counter(r[s]["guard_reason"] for r in cases))
        totals[s]["witness"]={"alarm":sum(r[s]["witness"]["alarm"] is True for r in cases),
                              "invalid":sum(r[s]["witness"]["alarm"] is None for r in cases)}
    summary=dict(n=len(rows),physics=physics,totals=totals,cases=cases,pairs=audit_pairs(cases,m))
    summary["passed"]=gate(summary)
    if split=="holdout":
        ix=np.random.default_rng(925).integers(12,size=(10000,12))
        for s in ("nominal","stress","drift","shared_drift","post6"):
            delta=[]
            for k in SEEDS[split]:
                block=[r for r in cases if r["args"][4]==k]
                delta.append(stats(block,s,PRIMARY)["light"]-stats(block,s,"fixed")["light"])
            totals[s]["interval_vs_fixed"]=np.quantile(np.array(delta)[ix].sum(1),[.025,.975]).tolist()
    return summary


def read_rows(root,split):
    rows=[r for p in sorted((root/split).glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    if [tuple(r["args"]) for r in rows]!=jobs(split):raise ValueError("cohort mismatch")
    return rows


def compact(root,split):
    rows=read_rows(root,split)
    out=root/split
    tmp=out/"packed";tmp.mkdir(exist_ok=False)
    for i,k in enumerate(SEEDS[split]):
        group=[r for r in rows if r["args"][4]==k]
        (tmp/f"{i:03}.xz").write_bytes(lzma.compress(f.j.d.c.t.d.c.canonical(group),preset=3))
    again=[r for p in sorted(tmp.glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    if again!=rows:raise ValueError("packing changed archive")
    for p in out.glob("*.xz"):p.unlink()
    for p in tmp.glob("*.xz"):p.replace(out/p.name)
    tmp.rmdir()
    if read_rows(root,split)!=rows:raise ValueError("packed cohort mismatch")


def collect(root,split):
    out=root/split;out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):raise ValueError("use new output directory")
    cohort=jobs(split)
    tasks=[(out/f"{i:03}.xz",cohort[i:i+2]) for i in range(0,len(cohort),2)]
    return tasks


def summary_path(root,split):
    return root/f"{split}_summary.json.xz"


def save_summary(root,split,z):
    summary_path(root,split).write_bytes(lzma.compress((json.dumps(z,sort_keys=True,allow_nan=False)+"\n").encode(),preset=6))
    # A small human/machine-readable audit without per-case duplication.
    f.j.old.dump(root/f"{split}_audit.json",{k:v for k,v in z.items() if k!="cases"})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("smoke","collect","compact","freeze","verify"))
    p.add_argument("--split",choices=tuple(SEEDS),default="dev")
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--workers",type=int,default=4)
    o=p.parse_args();root,split=o.root,o.split
    m=model()
    if o.action=="smoke":
        row=f.simulate(("smoke","box",39,43,9259000,135,1.),True)
        root.mkdir(exist_ok=True,parents=True)
        f.j.old.dump(root/"smoke.json",dict(args=row["args"],parity=row["parity"],trajectory=row["trajectory"],
                    outcome=row["outcome"],plan=row["plan"],results={s:evaluate(row,s,m) for s in STREAMS}))
        print("parity",row["parity"]);return
    if split=="holdout":
        selection=json.loads((root/"selection.json").read_bytes())
        if not selection["passed"]:raise ValueError("development gate failed")
    if o.action=="collect":
        tasks=collect(root,split)
        with ProcessPoolExecutor(o.workers) as pool:list(pool.map(f.collect,tasks))
        read_rows(root,split);return
    if o.action=="compact":
        compact(root,split);return
    z=analyze(read_rows(root,split),split,m)
    selection=dict(passed=z["passed"],bound_g=BOUND_G,primary=PRIMARY,model_sha=MODEL_SHA)
    if o.action=="freeze":
        save_summary(root,split,z)
        if split=="dev":f.j.old.dump(root/"selection.json",selection)
    else:
        assert json.loads(lzma.decompress(summary_path(root,split).read_bytes()))==z
        assert json.loads((root/f"{split}_audit.json").read_bytes())=={k:v for k,v in z.items() if k!="cases"}
        if split=="dev":assert json.loads((root/"selection.json").read_bytes())==selection
    print(split,z["physics"],"passed",z["passed"])


if __name__=="__main__":main()
