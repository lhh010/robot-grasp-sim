"""Causal relative jaw opening audit; no control changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np
from robot_grasp.so101 import bilateral_confirm as bc

w=bc.w
d=w.d
ROOT=Path("experiments/lift_relative_aperture")
SIZES={"dev":((38,40),(50,52)), "holdout":((35,37),(43,45),(49,50),(55,56),(58,60))}
SEEDS={"dev":range(8591000,8591006),"holdout":range(8590100,8590112)}
HISTORY=((d.ROOT/"holdout",d.jobs("holdout")), (Path("experiments/bounded_gap/holdout"),w.b.jobs("holdout")),
         (Path("experiments/burst_warning/holdout"),w.jobs("holdout")),
         (Path("experiments/bilateral_confirm/holdout"),bc.jobs("holdout")))
FEATURES=("opening_mm","delta_mm","rate_mm_s","relative_mm","relative_fraction")
WINDOWS=(0,*w.BURSTS)


def jobs(split):
    return [(split,shape,a,b,seed,m) for shape in d.c.ARMS for a,b in SIZES[split]
            for seed in SEEDS[split] for m in d.MASSES]


def observe(trace,keep,noise,gap,lift_end,end):
    lift=[]
    prev=None
    for j,x in enumerate(trace):
        src=x[0]; arrival=src+d.DELAY
        if arrival>end:
            break
        if not keep[j]:
            continue
        value=float(x[5]+gap[j])
        force=np.maximum(0.,np.asarray(x[2:4])+noise[j])
        if not np.isfinite(value) or not np.isfinite(force).all():
            raise ValueError("nonfinite delivered packet")
        if x[1]=="lift" and lift_end-50<src<=lift_end:
            lift.append((src,value))
        if x[1]!="place":
            prev=None
            continue
        if min(force)>2:
            ref=float(np.median([v for _,v in lift])) if len(lift)>=2 else None
            delta=value-prev["opening_mm"] if prev else None
            dt=2*(src-prev["source"]) if prev else None
            return dict(source=src,arrival=arrival,usable=arrival+1,force_N=force.tolist(),
                        opening_mm=value,previous=prev,delta_mm=delta,delta_time_ms=dt,
                        rate_mm_s=1000*delta/dt if dt else None,
                        previous_scheduled_low=bool(prev and dt==2*d.STRIDE and max(prev["force_N"])<.25),
                        reference_packets=[list(a) for a in lift],reference_mm=ref,
                        reference_age_ms=2*(arrival+1-lift[-1][0]) if ref is not None else None,
                        relative_mm=value-ref if ref is not None else None,
                        relative_fraction=(value-ref)/ref if ref is not None and ref>1 else None)
        prev=dict(source=src,arrival=arrival,opening_mm=value,force_N=force.tolist())
    return None


def score(row):
    base=w.evaluate(row)
    if base["group"] in ("reject","early"):
        return base
    r=row["runs"][0]; info=r["intervention"]
    deadline=info["planned"]["place"]
    end=min(deadline,info["abort"]["step"]-1) if info["abort"] else deadline
    trace=r["telemetry"]["trace"]; keep,noise,gap=d.n.v.channel(row["args"])
    for ms in WINDOWS:
        received=w.mask(trace,keep,deadline,ms)
        hit=observe(trace,received,noise,gap,info["planned"]["lift"],end)
        old=w.bilateral(trace,received,noise,end)
        if (hit or {}).get("usable")!=old:
            raise ValueError("bilateral parity")
        z=base[str(ms)]
        if hit:
            hit["lead_ms"]=2*(deadline+1-hit["usable"])
            hit["supplement"]=z["gap1"] is None or hit["lead_ms"]>z["gap1"]
            assert max(a[0]+d.DELAY for a in hit["reference_packets"])<=hit["arrival"] if hit["reference_packets"] else True
            assert z["bilateral"]==max(hit["lead_ms"],z["gap1"] or 0)
        base[str(ms)]["event"]=hit
    return base


def auc(fail,released):
    if not fail or not released:
        return None
    x=np.asarray(fail)[:,None]; y=np.asarray(released)[None,:]
    return float(np.mean((x<y)+.5*(x==y)))


def describe(events):
    out={}
    for f in FEATURES:
        values=[x[f] for x in events if x[f] is not None]
        out[f]=dict(n=len(values),missing=len(events)-len(values),
                    range=[min(values),max(values)] if values else None,
                    median=float(np.median(values)) if values else None)
    return out


def summarize(rows,expected):
    keys=[tuple(x["args"]) for x in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=set(expected):
        raise ValueError("cohort mismatch")
    cases=[score(x) for x in sorted(rows,key=lambda x:x["args"])]
    groups={g:sum(x["group"]==g for x in cases)
            for g in ("failed","released","alarm","reject","early")}
    def report(ms,subset,stratum):
        events={}
        for g in ("failed","released","alarm"):
            candidates=[x[str(ms)]["event"] for x in cases if x["group"]==g and
                        (stratum=="all" or (x["args"][1]=="cylinder" and x["args"][-1]==145))]
            events[g]=[x for x in candidates if x and
                        (subset=="all" or (subset=="supplement" and x["supplement"]) or
                         (subset=="low" and x["previous_scheduled_low"]))]
        complete={g:[x for x in a if x["relative_fraction"] is not None and
                     x["rate_mm_s"] is not None] for g,a in events.items()}
        age={g:[x["reference_age_ms"] for x in a if x["reference_age_ms"] is not None]
             for g,a in events.items()}
        return dict(counts={g:len(x) for g,x in events.items()},
                    complete_counts={g:len(x) for g,x in complete.items()},
                    complete_auc={f:auc([x[f] for x in complete["failed"]],
                                        [x[f] for x in complete["released"]]) for f in FEATURES},
                    reference_age_ms={g:[min(a),float(np.median(a)),max(a)] if a else None
                                      for g,a in age.items()},
                    features={g:describe(x) for g,x in events.items()},
                    auc={f:auc([x[f] for x in events["failed"] if x[f] is not None],
                               [x[f] for x in events["released"] if x[f] is not None]) for f in FEATURES})
    return dict(actual=sum(x["actual"] for x in cases),groups=groups,
                windows={str(ms):{subset:{s:report(ms,subset,s) for s in ("all","cylinder145")}
                                  for subset in ("all","supplement","low")} for ms in WINDOWS},cases=cases)


def read(root):
    rows=[]
    for path in sorted(root.rglob("*.xz")):
        obj=json.loads(lzma.decompress(path.read_bytes()))
        rows.extend(obj if isinstance(obj,list) else [obj])
    return rows


def collect(task):
    path,args=task
    rows=[d.simulate(x) for x in args]
    for row in rows: score(row)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(d.c.canonical(rows),preset=3))
    tmp.replace(path)
    print(path.name,"complete",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",required=True,choices=(*SIZES,"history"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    if a.split=="history":
        rows=[]; expected=[]
        for path,keys in HISTORY:
            rows.extend(read(path)); expected.extend(keys)
    else:
        expected=jobs(a.split); source=a.read or a.out
        if a.read is None:
            tasks=[(source/f"{i:03}.xz",expected[i:i+4]) for i in range(0,len(expected),4)]
            with ProcessPoolExecutor(max_workers=a.workers,max_tasks_per_child=1) as pool:
                list(pool.map(collect,[task for task in tasks if not task[0].exists()]))
        rows=read(source)
    result=summarize(rows,expected)
    d.f.live.m.write(a.out/"summary.json",result)


if __name__=="__main__":
    main()
