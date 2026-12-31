"""Stock-motion causal acceleration observability, with no control output."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import load_fusion as f, common_bias as old

ROOT = Path("experiments/acceleration_contrast")
PROTOCOL_SHA = "fdbb0d41e6d8787d560b3aebf0ca58780ac535e4d0a3d4f5f7bc470839bb4ad0"
TIMES = (240, 600, 1000)
STREAMS = ("ideal", "nominal", "stress")
PAD_SIGMA = 2*np.sqrt(2)*np.hypot(.04,.02)
JOINT_SIGMA = .024


def jobs():
    return [("preflight", shape, w, h, seed, mass, 1.)
            for seed in (9269100,9269101)
            for shape,w,h in (("box",37,44),("box",50,53),("cylinder",47,53))
            for mass in (135,155)]


def pairs(samples, arrivals, plan, deadline, ms, aligned=True):
    """Use only arrived producer packets; acceleration is centered on preceding solve."""
    ref = [samples[i] for i in sorted(arrivals)
           if arrivals[i] <= deadline+1 and samples[i][1]=="lower"
           and plan["lower"]-500 < samples[i][0] <= plan["lower"]]
    result = dict(ref_n=len(ref), eligible=[], counts=dict(center=0,paired=0,
                  geometry_and_accel=0,support=0), reason="reference")
    if len(ref)<16:
        return result
    bias=np.median([x[2] for x in ref],axis=0)
    offset=np.median([x[5] for x in ref],axis=0)
    if np.max(np.abs(bias))>.08 or np.max(np.abs(offset))>.15:
        return result
    result["reason"]="load"
    for i in sorted(arrivals):
        step,phase,tau,jac,_,pads=samples[i]
        if phase!="lift" or not 20<=step-plan["close"]<=(ms-40)//2:
            continue
        if arrivals[i]>deadline+1:
            continue
        result["counts"]["center"]+=1
        other=i+int(aligned)
        if other not in arrivals or arrivals[other]>deadline+1:
            continue
        astep,aphase,_,_,acc,_=samples[other]
        if aphase!="lift" or astep!=step+10*int(aligned):
            continue
        result["counts"]["paired"]+=1
        norm=float(np.linalg.norm(jac))
        if norm<.15 or abs(acc)>2.:
            continue
        result["counts"]["geometry_and_accel"]+=1
        support=pads-offset
        if min(support)<=0. or sum(support)<.5:
            continue
        result["counts"]["support"]+=1
        result["eligible"].append(dict(step=step,acc_step=astep,arrival=arrivals[i],
          acc_arrival=arrivals[other],available=max(arrivals[i],arrivals[other]),a=float(acc),
          t=.002*(step-plan["close"]),joint=float((tau-bias)@jac/(norm**2)),
          pads=float(sum(support)),norm=norm))
    return result


def fit(a,t,y,sigma,trend):
    """Weighted slope with channel-specific force intercept and optional time trend."""
    nuisance=np.column_stack((np.ones(len(a)),t)) if trend else np.ones((len(a),1))
    x=a/sigma
    z=nuisance/sigma[:,None]
    u=x-z@np.linalg.lstsq(z,x,rcond=None)[0]
    info=float(u@u)
    if info<1e-10:
        return dict(info=0.,slope_g=None,sd_g=None)
    # Remove nuisance directions by orthogonal projection; same as weighted OLS slope.
    v=y/sigma
    slope=float(u@v/info)
    return dict(info=info,slope_g=1000*slope,sd_g=float(1000/np.sqrt(info)))


def analyze_pairs(p):
    rows=p["eligible"]
    n=len(rows)
    result=dict(p,n=n,energy=0.,detrend_energy=0.,time_corr=None,fit={})
    pcols=lambda k:np.array([x[k] for x in rows],dtype=float)
    if n<3:
        return result
    a,t=pcols("a"),pcols("t")
    centered=a-a.mean()
    trend=np.column_stack((np.ones(n),t))
    detrend=a-trend@np.linalg.lstsq(trend,a,rcond=None)[0]
    energy=float(centered@centered)
    result.update(energy=energy,detrend_energy=float(detrend@detrend),
                  time_corr=float(np.corrcoef(a,t)[0,1]) if energy>1e-10 else None)
    for adjust in (False,True):
        fits={}
        for name,sigma in (("joint",JOINT_SIGMA/pcols("norm")),("pads",np.full(n,PAD_SIGMA))):
            y=pcols(name)
            v=fit(a,t,y,sigma,adjust)
            if v["slope_g"] is not None:
                for fault,y2 in (("additive",y-.06),("mass_equivalent",y-.006*(9.81+a))):
                    comparison=fit(a,t,y2,sigma,adjust)
                    v[fault+"_delta_g"]=comparison["slope_g"]-v["slope_g"]
            fits[name]=v
        info=sum(v["info"] for v in fits.values())
        fits["joint_pads_sd_g"]=float(1000/np.sqrt(info)) if info>0 else None
        result["fit"]["trend" if adjust else "intercept"]=fits
    return result


def examine(row,stream):
    result={}
    if row.get("gate")!="admitted":
        return {str(ms):dict(reason="admission") for ms in TIMES}
    samples,keep=f.source(row,stream)
    plan=row["plan"]
    cut=min(x for x in (row["abort"],row["early_open"],plan["lift"]) if x is not None)
    for ms in TIMES:
        deadline=plan["close"]+ms//2
        if deadline+1>=cut:
            result[str(ms)]=dict(reason="cutoff")
            continue
        _,arrivals,_=f.r.recover(samples,keep,3,deadline)
        result[str(ms)]=dict(remaining_ms=2*(cut-deadline),
          aligned=analyze_pairs(pairs(samples,arrivals,plan,deadline,ms)),
          original=analyze_pairs(pairs(samples,arrivals,plan,deadline,ms,False)))
    return result


def eligible(z):
    if "aligned" not in z:
        return False
    p=z["aligned"]
    sd=p["fit"].get("trend",{}).get("joint_pads_sd_g")
    return bool(p["n"]>=5 and sd is not None and sd<=10.)


def execute(task):
    path, args = task
    records=[f.simulate(x, parity=(x==jobs()[0])) for x in args]
    path.write_bytes(lzma.compress(json.dumps(records,allow_nan=False,separators=(",",":")).encode(),preset=3))


def analyze(rows):
    if [tuple(r["args"]) for r in rows]!=jobs():
        raise ValueError("preflight cohort changed")
    if rows[0].get("parity") is not True:
        raise ValueError("missing observer/control parity")
    model=old.model()
    cases=[dict(args=r["args"],outcome=r.get("outcome",{}),parity=r.get("parity"),
                **{s:examine(r,s) for s in STREAMS},
                comparator={s:old.evaluate(r,s,model) for s in STREAMS}) for r in rows]
    physics={k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
      for k in ("success","strict","alarm","collision","high","released")}
    totals={}
    for s in STREAMS:
        totals[s]={}
        for ms in TIMES:
            a=[c[s][str(ms)] for c in cases]
            z=[x["aligned"] for x in a if "aligned" in x]
            old_z=[x["original"] for x in a if "original" in x]
            def metric(vals):
                return [float(x) for x in (min(vals),np.median(vals),max(vals))] if vals else None
            sd=lambda x:x["fit"].get("trend",{}).get("joint_pads_sd_g")
            totals[s][str(ms)]=dict(qualifying=sum(eligible(x) for x in a),
              n=metric([x["n"] for x in z]), original_n=metric([x["n"] for x in old_z]),
              energy=metric([x["energy"] for x in z]), detrend_energy=metric([x["detrend_energy"] for x in z]),
              corr_abs=metric([abs(x["time_corr"]) for x in z if x["time_corr"] is not None]),
              sd_g=metric([sd(x) for x in z if sd(x) is not None]),
              intercept_sd_g=metric([x["fit"]["intercept"]["joint_pads_sd_g"] for x in z
                if x["fit"].get("intercept",{}).get("joint_pads_sd_g") is not None]),
              pad_sd_g=metric([x["fit"]["trend"]["pads"]["sd_g"] for x in z
                if x["fit"].get("trend",{}).get("pads",{}).get("sd_g") is not None]))
    safety=physics["strict"]==len(rows) and not any(physics[k] for k in ("alarm","collision","high"))
    early=totals["stress"]["240"]
    passed=safety and early["qualifying"]>=6 and early["n"] is not None and early["n"][0]>=5
    return dict(n=len(rows),physics=physics,totals=totals,passed=passed,cases=cases)


def check_replay(actual, expected, path=()):
    """Allow only roundoff in fitted diagnostics across LAPACK implementations."""
    if type(actual) is not type(expected):
        raise ValueError(path)
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError(path)
        for key in actual:
            check_replay(actual[key], expected[key], (*path, key))
        return
    if isinstance(actual, list):
        for i, (left, right) in enumerate(zip(actual, expected, strict=True)):
            check_replay(left, right, (*path, i))
        return
    if isinstance(actual, float):
        if not np.isfinite(actual) or not np.isfinite(expected):
            raise ValueError(path)
        key = path[-2] if path and isinstance(path[-1], int) and len(path)>1 else (path or ("",))[-1]
        if "fit" in path and key in ("slope_g", "additive_delta_g", "mass_equivalent_delta_g"):
            if abs(actual-expected) <= 1e-8 + 1e-10*abs(expected):
                return
        if key in ("info","detrend_energy","sd_g","pad_sd_g","joint_pads_sd_g","intercept_sd_g"):
            if abs(actual-expected) <= 1e-13*max(1.,abs(expected)):
                return
    if actual != expected:
        raise ValueError(f"replay differs at {path}: {actual} != {expected}")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("collect","verify"))
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--workers",type=int,default=4)
    opt=ap.parse_args()
    if hashlib.sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest()!=PROTOCOL_SHA:
        raise ValueError("protocol changed after freeze")
    out=opt.root/"preflight"
    if opt.action=="collect":
        out.mkdir(parents=True,exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("use a fresh destination")
        all_jobs=jobs()
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(execute,[(out/f"{i:02}.xz",all_jobs[i:i+6]) for i in (0,6)]))
    rows=[x for p in sorted(out.glob("[0-9][0-9].xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    summary=analyze(rows)
    compact={k:v for k,v in summary.items() if k!="cases"}
    if opt.action=="collect":
        (out/"cases.json.xz").write_bytes(lzma.compress(json.dumps(summary,allow_nan=False,
          separators=(",",":")).encode(),preset=3))
        (out/"summary.json").write_text(json.dumps(compact,indent=2,allow_nan=False)+"\n")
    else:
        check_replay(summary,json.loads(lzma.decompress((out/"cases.json.xz").read_bytes())))
        check_replay(compact,json.loads((out/"summary.json").read_bytes()))
    print(json.dumps(compact,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
