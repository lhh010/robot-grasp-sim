"""Offline independently calibrated table scale plus frozen lift discrimination."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import table_scale as s, common_bias as c

f,d=s.f,s.d
ROOT=Path("experiments/dual_confirmation")
PROTOCOL_SHA="789e2d56e77991345daa9e2ff9f2c594d9805fcbc17357e4a547874a34862ff9"
SEEDS={"dev":range(9301000,9301004),"holdout":range(9300100,9300112)}
OBJECTS={"dev":(("box",39,46),("box",51,55),("cylinder",47,54)),
         "holdout":(("box",34,42),("box",45,52),("box",54,61),("cylinder",42,49),("cylinder",51,58))}
STREAMS={"nominal":("nominal","nominal"),"stress":("stress","stress"),
         "drift":("drift","drift"),"scale_partial":("partial","stress"),
         "lift_post12":("stress","post12"),"lift_post20":("stress","post20"),
         "both6":("partial","post6"),"both12":("partial","post12"),"both20":("partial","post20"),
         "scale_missing":("missing","stress"),"scale_bad_cal":("bad_cal","stress"),
         "lift_missing":("stress","missing"),"lift_contaminated":("stress","contaminated"),
         "both_missing":("missing","missing")}
NORMAL=("nominal","stress","drift")
FAULT=("scale_partial","lift_post12","lift_post20","both6","both12","both20")
MISSING=("scale_missing","scale_bad_cal","lift_missing","lift_contaminated","both_missing")
RULES=("scale","learned","fixed","both")


def jobs(split):
    return [(split,sh,w,h,k,m,mu) for k in SEEDS[split] for sh,w,h in OBJECTS[split]
            for m in f.j.old.MASSES for mu in f.j.old.SURFACES[split]]


def confirm(scale,lift):
    """No model features, fault labels, truth, or future evidence: two valid decisions."""
    if scale is None or lift is None:
        reason="both_missing" if scale is None and lift is None else ("scale_missing" if scale is None else "lift_missing")
        return None,reason
    if scale and lift:
        return True,"both_light"
    if not scale and not lift:
        return False,"both_not_light"
    return False,"scale_only_light" if scale else "lift_only_light"


def lift_source(row,stream):
    if stream in ("post6","post12"):
        return c.source(row,stream)
    if stream!="post20":
        return f.source(row,stream)
    samples,keep=f.source(row,"stress")
    changed={}
    for i,(step,phase,tau,jac,acc,pads) in samples.items():
        if phase=="lift":
            delta=.020*(9.81+acc)
            tau=tau-delta*jac
            pads=pads-.5*delta
        changed[i]=(step,phase,tau,jac,acc,pads)
    return changed,keep


def payload(samples,phase=None):
    return [[int(i),int(x[0]),x[1],x[2].tolist(),x[3].tolist(),float(x[4]),x[5].tolist()]
       for i,x in sorted(samples.items()) if phase is None or x[1]==phase]


def verify_fault(stress,changed,kg):
    if list(stress)!=list(changed):
        raise ValueError("source mask changed")
    for i,x in stress.items():
        y=changed[i]
        if x[:2]!=y[:2] or not np.array_equal(x[3],y[3]) or x[4]!=y[4]:
            raise ValueError("source geometry or time changed")
        if x[1]!="lift":
            if not np.array_equal(x[2],y[2]) or not np.array_equal(x[5],y[5]):
                raise ValueError("pre-lift changed")
        else:
            delta=kg*(9.81+x[4])
            if not np.allclose(x[2]-y[2],delta*x[3],rtol=0,atol=1e-12) or not np.allclose(x[5]-y[5],.5*delta,rtol=0,atol=1e-12):
                raise ValueError("mass-equivalent fault changed")
    return True


def digest(z):
    return hashlib.sha256(json.dumps(z,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def evaluate(row,model):
    if row.get("gate")!="admitted":
        return dict(args=row["args"],scenarios={k:dict.fromkeys(RULES)|dict(reason="admission") for k in STREAMS})
    plan=row["plan"]
    cutoff=min(x for x in (row["abort"],row["early_open"],plan["lift"]) if x is not None)
    scale_end=plan["approach"]
    end=plan["close"]+120
    scale_streams={}
    for mode in sorted({v[0] for v in STREAMS.values()}):
        packets,calib=s.sample(row,mode)
        if any(arr<=scale_end and step>arr for step,arr,_ in packets):
            raise ValueError("noncausal scale")
        scale_streams[mode]=(s.decide(packets,calib,scale_end),packets,calib)
    st,stpack,stcal=scale_streams["stress"]
    part,partpack,partcal=scale_streams["partial"]
    if stcal!=partcal or [(x,y) for x,y,_ in stpack]!=[(x,y) for x,y,_ in partpack]:
        raise ValueError("scale fault mask/calibration changed")
    gain=s.device(row["args"][4])[0]
    if not np.allclose([x[2]-y[2] for x,y in zip(stpack,partpack,strict=True)],20*gain,rtol=0,atol=1e-10):
        raise ValueError("scale fault amplitude")
    stress,keep=f.source(row,"stress")
    ref_hash=digest(payload(stress,"lower"))
    lift={}
    for mode in sorted({v[1] for v in STREAMS.values()}):
        samples,mask=lift_source(row,mode)
        if mode.startswith("post"):
            if not np.array_equal(keep,mask):
                raise ValueError("transport changed")
            verify_fault(stress,samples,int(mode[4:])/1000.)
            if digest(payload(samples,"lower"))!=ref_hash:
                raise ValueError("reference changed")
        if end+1>=cutoff:
            z=dict.fromkeys(f.RULES)
            arrived={}
        else:
            data,arrived,_=f.r.recover(samples,mask,3,end)
            if any(v>end+1 or 10*i+22>v for i,v in arrived.items()):
                raise ValueError("future load or early arrival")
            z=f.score(data,plan,end)
            if mode in ("nominal","stress","drift") and z!=f.evaluate(row,mode)["240"]:
                raise ValueError("base lift changed")
        lift[mode]=dict(**d.decide(model,z),n=z.get("n",0),ref_n=z.get("ref_n",0),
           latest=max(arrived.values(),default=None),reference_digest=digest(payload(samples,"lower")))
    states={}
    for name,(sm,lm) in STREAMS.items():
        scale=scale_streams[sm][0]
        load=lift[lm]
        both,reason=confirm(scale["light"],load["learned"])
        states[name]=dict(scale=scale["light"],learned=load["learned"],fixed=load["fixed"],both=both,
                          reason=reason)
    return dict(args=row["args"],scale={k:v[0] for k,v in scale_streams.items()},lift=lift,
                scale_deadline=scale_end,lift_deadline=end,cutoff=cutoff,reference_hash=ref_hash,scenarios=states)


def stats(cases,scenario,rule):
    return s.counts([(x["args"][-2],x["scenarios"][scenario][rule]) for x in cases])


def decision_gate(n,physics,totals):
    checks={"physical":physics["strict"]==n and physics["released"]==n and not any(
            physics[k] for k in ("collision","high","alarm"))}
    for k in NORMAL+FAULT:
        z=totals[k]["both"]
        checks[k]=z["heavy_as_light"]==0 and z["light"]>=n/(4 if k in NORMAL else 8)
    for k in MISSING:
        checks[k]=totals[k]["both"]["missing"]==n
    return bool(all(checks.values())),checks


def analyze(rows,split):
    if [tuple(x["args"]) for x in rows]!=jobs(split):
        raise ValueError("cohort")
    for left,right in zip(rows[::2],rows[1::2],strict=True):
        if any(left.get(k)!=right.get(k) for k in ("status","frames","candidate","gate","path_hash")):
            raise ValueError("surface changed plan")
    model=c.model()
    cases=[evaluate(r,model) for r in rows]
    totals={}
    for k in STREAMS:
        totals[k]={rule:stats(cases,k,rule) for rule in RULES}
        totals[k]["reasons"]=dict(Counter(x["scenarios"][k]["reason"] for x in cases))
        totals[k]["reasons_by_mass"]={str(m):dict(Counter(x["scenarios"][k]["reason"] for x in cases if x["args"][-2]==m)) for m in (135,155)}
        for m in (135,155):
            for x in cases:
                if x["args"][-2]==m and x["scenarios"][k]["both"] is True:
                    if not all(x["scenarios"][k][v] is True for v in ("scale","learned")):
                        raise ValueError("unconfirmed light")
        if split=="holdout":
            rng=np.random.default_rng(930)
            ix=rng.integers(12,size=(10000,12))
            for rule in RULES:
                for metric in ("light","heavy_as_light"):
                    blocks=np.array([stats([x for x in cases if x["args"][4]==seed],k,rule)[metric]
                                     for seed in SEEDS[split]])
                    totals[k][rule][metric+"_interval"]=np.quantile(blocks[ix].sum(1),[.025,.975]).tolist()
    physics={k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
             for k in ("success","strict","alarm","collision","high","released")}
    passed,checks=decision_gate(len(rows),physics,totals)
    return dict(n=len(rows),physics=physics,totals=totals,passed=passed,checks=checks,cases=cases)


def collect(task):
    path,args=task
    rows=[s.simulate(x) for x in args]
    path.write_bytes(lzma.compress(json.dumps(rows,allow_nan=False,separators=(",",":")).encode(),preset=3))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("smoke","collect","verify"))
    ap.add_argument("--split",choices=tuple(SEEDS),default="dev")
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--workers",type=int,default=4)
    opt=ap.parse_args()
    if hashlib.sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest()!=PROTOCOL_SHA:
        raise ValueError("protocol changed")
    if opt.action=="smoke":
        row=s.simulate(("smoke","box",39,46,9309000,135,1.),True)
        opt.root.mkdir(parents=True,exist_ok=True)
        smoke={k:row[k] for k in ("args","parity","trajectory","outcome")}
        smoke["standard_g"]=s.standard()
        (opt.root/"smoke.json").write_text(json.dumps(smoke,allow_nan=False,indent=2)+"\n")
        print("parity",smoke["parity"],"100g standard",smoke["standard_g"])
        return
    if opt.split=="holdout":
        dev=json.loads((opt.root/"dev"/"summary.json").read_bytes())
        if not dev["passed"]:
            raise ValueError("development gate failed")
    out=opt.root/opt.split
    if opt.action=="collect":
        out.mkdir(parents=True,exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("use fresh output")
        assignments=jobs(opt.split)
        size=len(assignments)//len(SEEDS[opt.split])
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(collect,[(out/f"{i:03}.xz",assignments[i:i+size]) for i in range(0,len(assignments),size)]))
    rows=[x for p in sorted(out.glob("[0-9][0-9][0-9].xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    result=analyze(rows,opt.split)
    compact={k:v for k,v in result.items() if k!="cases"}
    if opt.action=="collect":
        (out/"summary.json").write_text(json.dumps(compact,indent=2,allow_nan=False)+"\n")
        (out/"cases.json.xz").write_bytes(lzma.compress(json.dumps(result,allow_nan=False,separators=(",",":")).encode(),preset=3))
    elif compact!=json.loads((out/"summary.json").read_bytes()) or result!=json.loads(lzma.decompress((out/"cases.json.xz").read_bytes())):
        raise ValueError("replay drift")
    print(json.dumps(compact,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
