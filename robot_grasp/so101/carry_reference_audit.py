"""Causal fixed windows for reference freshness and drift; no actuation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path
import numpy as np
from robot_grasp.so101 import burst_warning as w

d=w.d
ROOT=Path("experiments/carry_reference_audit")
KEYS=("lift100","carry_early200","carry_late100","carry_late200")
WINDOWS=(0,*w.BURSTS)
SIZES={"dev":((39,41),(51,53)),"holdout":((36,38),(44,46),(50,49),(56,55),(59,58))}
SEEDS={"dev":range(8651000,8651006),"holdout":range(8650100,8650118)}


def jobs(split):
    return [(split,s,a,b,k,m) for s in d.c.ARMS for a,b in SIZES[split]
            for k in SEEDS[split] for m in d.MASSES]


def reference(packets,usable,opening):
    """Packets are delivered (source step, noisy opening) pairs."""
    if len(packets)<2:
        return dict(n=len(packets),packets=[list(p) for p in packets],ref_mm=None,
                    relative_mm=None,latest_age_ms=None,median_age_ms=None,span_mm=None,
                    change_mm=None)
    steps,values=zip(*packets)
    if max(steps)+d.DELAY>=usable:
        raise ValueError("not-yet-usable reference")
    ref=float(np.median(values))
    return dict(n=len(packets),packets=[list(p) for p in packets],ref_mm=ref,
                relative_mm=opening-ref,latest_age_ms=2*(usable-max(steps)),
                median_age_ms=2*(usable-float(np.median(steps))),
                span_mm=max(values)-min(values),change_mm=values[-1]-values[0])


def observe(trace,keep,noise,gap,planned,end):
    windows={key:[] for key in KEYS}
    lift=planned["lift"]; carry=planned["carry"]
    for j,x in enumerate(trace):
        src=x[0]; arrival=src+d.DELAY
        if arrival>end:
            break
        if not keep[j]:
            continue
        opening=float(x[5]+gap[j])
        force=np.maximum(0.,np.asarray(x[2:4])+noise[j])
        if not np.isfinite(opening) or not np.isfinite(force).all():
            raise ValueError("nonfinite received packet")
        if x[1]=="lift" and lift-50<src<=lift:
            windows["lift100"].append((src,opening))
        if x[1]=="carry":
            if lift<src<=lift+100:
                windows["carry_early200"].append((src,opening))
            if carry-100<src<=carry:
                windows["carry_late200"].append((src,opening))
            if carry-50<src<=carry:
                windows["carry_late100"].append((src,opening))
        if x[1]=="place" and min(force)>2:
            refs={key:reference(v,arrival+1,opening) for key,v in windows.items()}
            base=refs["lift100"]["ref_mm"]
            drift={k:(r["ref_mm"]-base if r["ref_mm"] is not None and base is not None
                      else None) for k,r in refs.items() if k!="lift100"}
            return dict(source=src,arrival=arrival,usable=arrival+1,opening_mm=opening,
                        force_N=force.tolist(),references=refs,drift_mm=drift)
    return None


def score(row):
    base=w.evaluate(row)
    if base["group"] in ("reject","early"):
        return base
    r=row["runs"][0]; info=r["intervention"]; planned=info["planned"]
    deadline=planned["place"]
    end=min(deadline,info["abort"]["step"]-1) if info["abort"] else deadline
    trace=r["telemetry"]["trace"];keep,noise,gap=d.n.v.channel(row["args"])
    for ms in WINDOWS:
        mask=w.mask(trace,keep,deadline,ms)
        hit=observe(trace,mask,noise,gap,planned,end)
        if (hit or {}).get("usable")!=w.bilateral(trace,mask,noise,end):
            raise ValueError("first bilateral timing drift")
        old=base[str(ms)]
        if hit:
            hit["lead_ms"]=2*(deadline+1-hit["usable"])
            hit["supplement"]=old["gap1"] is None or hit["lead_ms"]>old["gap1"]
            assert old["bilateral"]==max(hit["lead_ms"],old["gap1"] or 0)
        old["event"]=hit
    return base


def auc_pairs(x,y):
    x=np.asarray(x)[:,None]; y=np.asarray(y)[None,:]
    return (x<y)+.5*(x==y)


def auc(x,y):
    return float(auc_pairs(x,y).mean()) if len(x) and len(y) else None


def desc(values):
    values=[v for v in values if v is not None]
    return dict(n=len(values),range=[min(values),max(values)] if values else None,
                median=float(np.median(values)) if values else None)


def paired(fails,releases,key,seeds):
    # Same exact available records for both methods.
    members=[[r for r in group if r["event"]["references"]["lift100"]["relative_mm"] is not None
              and r["event"]["references"][key]["relative_mm"] is not None] for group in (fails,releases)]
    def val(group,k):
        return [r["event"]["references"][k]["relative_mm"] for r in group]
    left,right=members
    out=dict(n=[len(left),len(right)],lift_auc=auc(val(left,"lift100"),val(right,"lift100")),
             carry_auc=auc(val(left,key),val(right,key)))
    if not left or not right:
        return dict(out,improved=None,worsened=None,tied=None,boot_delta95=None,boot_defined=0)
    delta=auc_pairs(val(left,key),val(right,key))-auc_pairs(val(left,"lift100"),val(right,"lift100"))
    out.update(improved=int((delta>0).sum()),worsened=int((delta<0).sum()),tied=int((delta==0).sum()))
    # Whole-seed resampling; no pool across masks. Sparse classes may be absent in a resample.
    rng=np.random.default_rng(86534); weights=np.zeros((2000,len(seeds)),dtype=int)
    for i,ix in enumerate(rng.integers(len(seeds),size=(2000,len(seeds)))):
        weights[i]=np.bincount(ix,minlength=len(seeds))
    lx=weights[:,[seeds.index(r["args"][4]) for r in left]]
    rx=weights[:,[seeds.index(r["args"][4]) for r in right]]
    numerator=np.einsum("bi,ij,bj->b",lx,delta,rx)
    denom=lx.sum(1)*rx.sum(1);valid=denom>0
    return dict(out,boot_delta95=np.quantile(numerator[valid]/denom[valid],[.025,.975]).tolist()
                if valid.any() else None,boot_defined=int(valid.sum()))


def report(cases,ms,subset,stratum,seeds):
    groups={}
    for g in ("failed","released","alarm"):
        items=[dict(args=x["args"],event=x[str(ms)]["event"]) for x in cases if x["group"]==g
               and (stratum=="all" or (x["args"][1]=="cylinder" and x["args"][-1]==145))]
        groups[g]=[r for r in items if r["event"] and (subset=="all" or r["event"]["supplement"])]
    results=dict(counts={g:len(a) for g,a in groups.items()},refs={})
    for key in KEYS:
        stats={}
        for g,rows in groups.items():
            refs=[r["event"]["references"][key] for r in rows]
            lift=[r["event"]["references"]["lift100"] for r in rows]
            stats[g]={f:desc([r[f] for r in refs]) for f in
                      ("n","relative_mm","latest_age_ms","median_age_ms","span_mm","change_mm")}
            stats[g]["missing"]=sum(r["ref_mm"] is None for r in refs)
            if key!="lift100":
                stats[g]["coverage"]={f"{a}{b}":sum((lr["ref_mm"] is not None)==a and
                       (cr["ref_mm"] is not None)==b for lr,cr in zip(lift,refs))
                       for a in (0,1) for b in (0,1)}
                stats[g]["drift_mm"]=desc([r["event"]["drift_mm"][key] for r in rows])
        vals=[[r["event"]["references"][key]["relative_mm"] for r in groups[g]
               if r["event"]["references"][key]["relative_mm"] is not None]
              for g in ("failed","released")]
        entry=dict(stats=stats,auc=auc(*vals))
        if key!="lift100":
            entry["paired"]=paired(groups["failed"],groups["released"],key,seeds)
        results["refs"][key]=entry
    return results


def read(root):
    rows=[]
    for path in sorted(root.rglob("*.xz")):
        obj=json.loads(lzma.decompress(path.read_bytes()))
        rows.extend(obj if isinstance(obj,list) else [obj])
    return rows


def summarize(rows,expected):
    keys=[tuple(x["args"]) for x in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=set(expected):
        raise ValueError("cohort mismatch")
    cases=[score(x) for x in sorted(rows,key=lambda x:x["args"])]
    seeds=sorted({x[4] for x in expected})
    return dict(actual=sum(x["actual"] for x in cases),
                groups={g:sum(x["group"]==g for x in cases)
                        for g in ("failed","released","alarm","reject","early")},
                windows={str(ms):{subset:{s:report(cases,ms,subset,s,seeds)
                          for s in ("all","cylinder145")} for subset in ("all","supplement")}
                         for ms in WINDOWS},cases=cases)


def history(root):
    rows=[]; prior=[]
    for split in ("dev","holdout"):
        rows.extend(read(root/split))
        prior.extend(json.loads((root/split/"summary.json").read_text())["cases"])
    expected=[tuple(x["args"]) for x in prior]
    result=summarize(rows,expected)
    lookup={tuple(x["args"]):x for x in prior}
    for x in result["cases"]:
        old=lookup[tuple(x["args"])]
        assert x["group"]==old["group"] and x["actual"]==old["actual"]
        if x["group"] in ("early","reject"):
            continue
        for ms in WINDOWS:
            a=x[str(ms)]["event"]; b=old[str(ms)]["event"]
            assert bool(a)==bool(b)
            for k in ("adjacent","gap1","bilateral"):
                assert x[str(ms)][k]==old[str(ms)][k]
            if a:
                for k in ("source","arrival","usable","lead_ms","supplement","opening_mm"):
                    assert a[k]==b[k]
                ref=a["references"]["lift100"]
                assert ref["packets"]==b["reference_packets"]
                assert ref["ref_mm"]==b["reference_mm"] and ref["relative_mm"]==b["relative_mm"]
                assert ref["latest_age_ms"]==b["reference_age_ms"]
    return result


def collect(task):
    path,args=task
    rows=[d.simulate(x) for x in args]
    for row in rows:
        score(row)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(d.c.canonical(rows),preset=4));tmp.replace(path)
    print(path.name,"complete",flush=True)


def save(out,result):
    # Keep per-case records in small reproducible shards and a convenient summary.
    cases=result.pop("cases")
    d.f.live.m.write(out/"summary.json",result)
    (out/"cases.json.xz").write_bytes(lzma.compress(d.c.canonical(cases),preset=4))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",required=True,choices=(*SIZES,"history"))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.split=="history":
        if a.read is None:
            p.error("--read verified alpha.33 experiment archive required")
        result=history(a.read)
    else:
        expected=jobs(a.split);source=a.read or a.out
        if a.read is None:
            tasks=[(source/f"{i:03}.xz",expected[i:i+8]) for i in range(0,len(expected),8)]
            with ProcessPoolExecutor(max_workers=a.workers,max_tasks_per_child=1) as pool:
                list(pool.map(collect,[task for task in tasks if not task[0].exists()]))
        # Exclude derived cases when reading archived physical trajectories.
        rows=[x for path in sorted(source.glob("[0-9][0-9][0-9].xz"))
              for x in json.loads(lzma.decompress(path.read_bytes()))]
        result=summarize(rows,expected)
    save(a.out,result)


if __name__=="__main__":
    main()
