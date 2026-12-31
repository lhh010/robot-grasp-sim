"""Offline early load information audit of alpha.69/70; never a controller."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import acceleration_contrast as a, balanced_lift as b

ROOT = Path("experiments/observation_budget")
MS = 240
CAP = 2.
TARGET_G = 10.
N_REPLAY = 64
MODES = ("drop_ideal","full_ideal","instant_ideal","drop_stress","full_stress","instant_stress")
GROUPS = ("alpha69_stock","alpha70_stock","alpha70_balanced")
MANIFEST_SHA = "98bffbf9d29e6620d6fb5876ea1bc153a6e2ce71183909f0c2890045a534a8b1"
PROTOCOL_SHA = "602948e2590bd8acfe9c41bef62e39d7a5bbec99530b31696b4874f44e01962a"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archived():
    manifest = ROOT/"input.sha256"
    if sha(manifest)!=MANIFEST_SHA:
        raise ValueError("changed manifest")
    for line in manifest.read_text().splitlines():
        h,p=line.split()
        if sha(Path(p))!=h:
            raise ValueError("changed input "+p)
    rows69=[r for p in sorted((a.ROOT/"preflight").glob("[0-9][0-9].xz"))
            for r in json.loads(lzma.decompress(p.read_bytes()))]
    pairs70=[json.loads(lzma.decompress(p.read_bytes()))
             for p in sorted((b.ROOT/"preflight").glob("[0-9][0-9].xz"))]
    if [tuple(r["args"]) for r in rows69]!=a.jobs() or len(pairs70)!=12:
        raise ValueError("archive count")
    for pair,args in zip(pairs70,b.jobs(),strict=True):
        b.check(pair,args)
    if ({r["args"][4] for r in rows69}&{p["stock"]["args"][4] for p in pairs70}
        or not rows69[0].get("parity")):
        raise ValueError("archive pairing")
    return dict(alpha69_stock=rows69,alpha70_stock=[x["stock"] for x in pairs70],
                alpha70_balanced=[x["balanced"] for x in pairs70])


def cutoff(row):
    return min(x for x in (row["abort"],row["early_open"],row["plan"]["lift"]) if x is not None)


def arrivals_for(row,samples,keep,kind,deadline):
    if kind=="instant":
        return {i:int(x[0]) for i,x in samples.items() if x[0]<=deadline+1}
    if kind=="full":
        keep=np.ones(len(keep),dtype=bool)
    elif kind!="drop":
        raise ValueError(kind)
    _, arrivals,_=a.f.r.recover(samples,keep,3,deadline)
    return arrivals


def pair_replay(row,mode):
    if mode not in MODES:
        raise ValueError(mode)
    kind,stream=mode.split("_")
    deadline=row["plan"]["close"]+MS//2
    if deadline+1>=cutoff(row):
        raise ValueError("archived cutoff precedes comparison")
    samples,_=a.f.source(row,stream)
    _,keep=a.f.source(row,"stress")
    arrivals=arrivals_for(row,samples,keep,kind,deadline)
    # Instantaneous counterfactual extends the force-center window only up to the
    # same deadline, never allows a center whose needed +20ms packet is not ready.
    p=a.pairs(samples,arrivals,row["plan"],deadline,MS+(40 if kind=="instant" else 0))
    z=a.analyze_pairs(p)
    for v in p["eligible"]:
        if v["available"]>deadline+1 or v["acc_step"]!=v["step"]+10:
            raise ValueError("noncausal pair")
    s=z["fit"].get("trend",{})
    q=z["fit"].get("intercept",{})
    brief=dict(n=z["n"],ref_n=z["ref_n"],counts=z["counts"],reason=z["reason"],
      deadline=deadline,remaining_ms=2*(cutoff(row)-deadline),
      energy=z["energy"],detrend_energy=z["detrend_energy"],
      sd_g=s.get("joint_pads_sd_g"),intercept_sd_g=q.get("joint_pads_sd_g"),
      info=sum(s.get(k,{}).get("info",0.) for k in ("joint","pads")),
      intercept_info=sum(q.get(k,{}).get("info",0.) for k in ("joint","pads")),
      qualified=a.eligible(dict(aligned=z)),
      ids=[[v["step"],v["acc_step"],v["arrival"],v["acc_arrival"]] for v in p["eligible"]])
    return p,brief


def design_matrix(t,precision,trend):
    """Return PSD residual information matrix for weighted slope design."""
    t=np.asarray(t,dtype=float)
    w=np.sqrt(np.asarray(precision,dtype=float))
    if t.ndim!=1 or w.shape!=t.shape or not np.isfinite(w).all():
        raise ValueError("invalid weights")
    base=np.column_stack((np.ones(len(t)),t)) if trend else np.ones((len(t),1))
    z=base*w[:,None]
    residual=(np.eye(len(t))-z@np.linalg.pinv(z))*w[None,:]
    return residual.T@residual


def max_information(t,norm,trend):
    """Exact vertex max for the relaxed [-2,+2] acceleration hypercube."""
    n=len(t)
    if n==0:
        return dict(info=0.,sd_g=None,loose_info=0.,noise_scale_for_target=None)
    if not 0<n<=12 or len(norm)!=n:
        raise ValueError("budget exceeds frozen early clock")
    wj=(np.asarray(norm)/a.JOINT_SIGMA)**2
    wp=np.full(n,1/a.PAD_SIGMA**2)
    matrix=design_matrix(t,wj,trend)+design_matrix(t,wp,trend)
    corners=CAP*(2*((np.arange(1<<n)[:,None]>>np.arange(n))&1)-1)
    info=float(np.max(np.einsum("bi,ij,bj->b",corners,matrix,corners)))
    loose=float(CAP**2*sum(wj+wp))
    if info<-1e-10 or info>loose+1e-8:
        raise ValueError("invalid information envelope")
    if info<1e-10:
        info=0.
    sd=float(1000/np.sqrt(info)) if info else None
    return dict(info=info,sd_g=sd,loose_info=loose,
                noise_scale_for_target=TARGET_G/sd if sd else None)


def raw_bound(row,kind):
    if kind not in ("full","instant"):
        raise ValueError(kind)
    delay=21 if kind=="full" else 0
    plan=row["plan"]
    deadline=plan["close"]+MS//2
    t,norm,ids=[],[],[]
    trace=row["trace"]
    for i,(x,y) in enumerate(zip(trace,trace[1:])):
        step,phase=x[:2]
        if step!=10*i+1 or y[0]!=step+10:
            raise ValueError("source grid")
        if phase!="lift" or y[1]!="lift" or not 20<=step-plan["close"]:
            continue
        if kind=="full" and step-plan["close"]>(MS-40)//2:
            continue
        if y[0]+delay>deadline+1:
            continue
        ids.append(step)
        t.append((step-plan["close"])*.002)
        norm.append(float(np.linalg.norm(x[-1])))
    return dict(n=len(t),steps=ids,intercept=max_information(t,norm,False),
                trend=max_information(t,norm,True))


def fused_slope(acc,ts,norm,joint,pads):
    estimates=[a.fit(acc,ts,y,sigma,True) for y,sigma in
               ((joint,a.JOINT_SIGMA/norm),(pads,np.full(len(acc),a.PAD_SIGMA)))]
    info=sum(v["info"] for v in estimates)
    if info<=0:
        return None,None
    slope=sum(v["slope_g"]*v["info"] for v in estimates if v["slope_g"] is not None)/info
    return float(slope),float(1000/np.sqrt(info))


def fixed_replay(row,p):
    entries=p["eligible"]
    if len(entries)<3:
        return dict(n=len(entries),clean=None,replicas=0)
    col=lambda k:np.array([v[k] for v in entries],dtype=float)
    ids=np.asarray([v["acc_step"] for v in entries],dtype=int)
    if np.any((ids-1)%10):
        raise ValueError("noise index")
    _,shape,w,h,seed,mass,_=row["args"]
    noise=np.random.default_rng([9280,seed,w,h,int(shape=="box")]).normal(0,.30,(N_REPLAY,500))
    acc,t,norm=col("a"),col("t"),col("norm")
    fake=mass/1000*(9.81+acc)  # mathematical evaluator only; never a sensor input
    force={"measured":(col("joint"),col("pads")),"oracle":(fake,fake)}
    result=dict(n=len(acc),replicas=N_REPLAY,clean={},noisy={})
    for key,(y1,y2) in force.items():
        slope,sd=fused_slope(acc,t,norm,y1,y2)
        result["clean"][key]=dict(slope_g=slope,sd_g=sd)
        values=[fused_slope(acc+eps[(ids-1)//10],t,norm,y1,y2) for eps in noise]
        valid=[v for v in values if v[0] is not None]
        result["noisy"][key]=dict(valid=len(valid),median_abs_error=stats([abs(v[0]-mass) for v in valid]),
          slopes=stats([v[0] for v in valid]),sd_g=stats([v[1] for v in valid]),
          below145=sum(v[0]<145. for v in valid),
          apparently_precise=sum(v[1]<=TARGET_G for v in valid))
    return result


def stats(x):
    return [float(v) for v in (min(x),np.median(x),max(x))] if x else None


def examine(row):
    if row.get("gate")!="admitted":
        raise ValueError("archive not admitted")
    obs={}
    for mode in MODES:
        p,z=pair_replay(row,mode)
        obs[mode]=z
        if mode=="full_ideal":
            replay=fixed_replay(row,p)
    bounds={k:raw_bound(row,k) for k in ("full","instant")}
    for mode in MODES:
        bound=bounds["instant" if mode.startswith("instant") else "full"]
        for trend,metric in (("trend","info"),("intercept","intercept_info")):
            if obs[mode][metric]>bound[trend]["info"]+1e-7:
                raise ValueError("measured info exceeds relaxed upper bound")
        if obs[mode]["n"]>bound["n"]:
            raise ValueError("packet budget")
    return dict(args=row["args"],outcome=row["outcome"],obs=obs,bounds=bounds,replay=replay)


def summarize(cases):
    transport={}
    for mode in MODES:
        z=[x["obs"][mode] for x in cases]
        transport[mode]=dict(n=stats([v["n"] for v in z]),
           evaluable=sum(v["sd_g"] is not None for v in z),qualifying=sum(v["qualified"] for v in z),
           sd_g=stats([v["sd_g"] for v in z if v["sd_g"] is not None]),
           intercept_sd_g=stats([v["intercept_sd_g"] for v in z if v["intercept_sd_g"] is not None]),
           detrend_energy=stats([v["detrend_energy"] for v in z]))
    bounds={}
    for mode in ("full","instant"):
        z=[x["bounds"][mode] for x in cases]
        bounds[mode]=dict(n=stats([v["n"] for v in z]))
        for f in ("intercept","trend"):
            s=[v[f]["sd_g"] for v in z if v[f]["sd_g"] is not None]
            bounds[mode][f]=dict(sd_g=stats(s),possible=sum(v<=TARGET_G for v in s),
               noise_scale_for_target=stats([v[f]["noise_scale_for_target"] for v in z
                                            if v[f]["noise_scale_for_target"] is not None]))
    replay={}
    for key in ("measured","oracle"):
        valid=[x for x in cases if x["replay"]["clean"] and x["replay"]["clean"][key]["slope_g"] is not None]
        replay[key]=dict(clean_n=len(valid),clean_median_abs_g=stats([abs(x["replay"]["clean"][key]["slope_g"]-x["args"][-2]) for x in valid]))
        for mass in (135,155):
            z=[x["replay"]["noisy"][key] for x in valid if x["args"][-2]==mass]
            replay[key][str(mass)]=dict(valid=sum(v["valid"] for v in z),
                 below145=sum(v["below145"] for v in z),apparently_precise=sum(v["apparently_precise"] for v in z),
                 per_case_median_abs_g=stats([v["median_abs_error"][1] for v in z if v["median_abs_error"]]))
    return dict(n=len(cases),strict=sum(bool(x["outcome"].get("strict")) for x in cases),
                transport=transport,bounds=bounds,replay=replay)


def check_replay(actual,expected,path=()):
    """Counts, IDs and structure exact; only floating-point roundoff tolerated."""
    if type(actual) is not type(expected):
        raise ValueError(f"type drift {path}")
    if isinstance(actual,dict):
        if actual.keys()!=expected.keys():
            raise ValueError(f"key drift {path}")
        for k in actual:
            check_replay(actual[k],expected[k],(*path,k))
    elif isinstance(actual,list):
        if len(actual)!=len(expected):
            raise ValueError(f"length drift {path}")
        for i,(x,y) in enumerate(zip(actual,expected,strict=True)):
            check_replay(x,y,(*path,i))
    elif isinstance(actual,float):
        if not (np.isfinite(actual) and np.isfinite(expected) and
                abs(actual-expected)<=1e-6+1e-10*abs(expected)):
            raise ValueError(f"float drift {path}: {actual} != {expected}")
    elif actual!=expected:
        raise ValueError(f"data drift {path}")


def prior_crosscheck(cases):
    """Exact packet count/qualifiers and roundoff-matched alpha.69/70 pressure fit."""
    expected69=json.loads((a.ROOT/"preflight"/"summary.json").read_bytes())
    summary=summarize(cases["alpha69_stock"])["transport"]["drop_stress"]
    old=expected69["totals"]["stress"]["240"]
    for key in ("n","qualifying","sd_g","intercept_sd_g","detrend_energy"):
        check_replay(summary[key],old[key])
    old70=json.loads((b.ROOT/"preflight"/"summary.json").read_bytes())
    for mode in b.MODES:
        for case,v in zip(cases["alpha70_"+mode],old70[mode]["times"]["240"]["cases"],strict=True):
            z=case["obs"]["drop_stress"]
            check_replay(z["n"],v["n"])
            check_replay(z["qualified"],v["eligible"])
            check_replay(z["sd_g"],v["sd_g"])


def analyze():
    rows=archived()
    cases={k:[examine(x) for x in rows[k]] for k in GROUPS}
    prior_crosscheck(cases)
    return dict(physical_reruns=0,archived_trajectories=sum(map(len,cases.values())),
                groups={k:summarize(cases[k]) for k in GROUPS},cases=cases)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("audit","verify"))
    ap.add_argument("--root",type=Path,default=ROOT)
    opt=ap.parse_args()
    if sha(ROOT/"PROTOCOL.md")!=PROTOCOL_SHA:
        raise ValueError("protocol changed")
    data=analyze()
    compact={k:v for k,v in data.items() if k!="cases"}
    if opt.action=="audit":
        opt.root.mkdir(parents=True,exist_ok=True)
        if any((opt.root/n).exists() for n in ("cases.json.xz","summary.json")):
            raise ValueError("use fresh destination")
        (opt.root/"cases.json.xz").write_bytes(lzma.compress(json.dumps(data,allow_nan=False,
                separators=(",",":")).encode(),preset=3))
        (opt.root/"summary.json").write_text(json.dumps(compact,indent=2,allow_nan=False)+"\n")
    else:
        check_replay(data,json.loads(lzma.decompress((opt.root/"cases.json.xz").read_bytes())))
        check_replay(compact,json.loads((opt.root/"summary.json").read_bytes()))
    print(json.dumps(compact,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
