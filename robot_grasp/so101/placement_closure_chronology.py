"""Delivered jaw-closure chronology and paired carry loss, observational only."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path
import numpy as np
from robot_grasp.so101 import burst_warning as w

d=w.d
ROOT=Path("experiments/placement_closure_chronology")
LANES=("0","320","240","160","carry_early","carry_late")
LEVELS=(3,10)
SIZES={"dev":((40,41),(52,54)),"holdout":((37,39),(45,43),(50,51),(55,57),(60,59))}
SEEDS={"dev":range(8751000,8751006),"holdout":range(8750100,8750118)}


def jobs(split):
    return [(split,s,a,b,k,m) for s in d.c.ARMS for a,b in SIZES[split]
            for k in SEEDS[split] for m in d.MASSES]


def carry_mask(trace,keep,carry_end,lane):
    indices=[j for j,x in enumerate(trace) if x[1]=="carry" and carry_end-100<x[0]<=carry_end]
    # The stock admitted path has ten planned carry slots; if an earlier
    # stop truncates a trace, still mask only existing scheduled slots.
    scheduled=[j for j in indices if (trace[j][0]<=carry_end-50)==(lane=="carry_early")]
    result=keep.copy()
    result[scheduled]=False
    if len(indices)==10 and len(scheduled)!=5:
        raise ValueError("wrong carry burst width")
    return result,[trace[j][0] for j in scheduled]


def reference(packets):
    return dict(packets=[list(x) for x in packets],
                ref_mm=float(np.median([v for _,v in packets])) if len(packets)>=2 else None)


def collect_packets(trace,keep,noise,gap,planned,end):
    lift=[];carry=[];place=[];bilateral=None
    for j,x in enumerate(trace):
        src=x[0]; arrival=src+d.DELAY
        if arrival>end:
            break
        if not keep[j]:
            continue
        opening=float(x[5]+gap[j])
        force=np.maximum(0.,np.asarray(x[2:4])+noise[j])
        if not np.isfinite(opening) or not np.isfinite(force).all():
            raise ValueError("nonfinite delivered packet")
        if x[1]=="lift" and planned["lift"]-50<src<=planned["lift"]:
            lift.append((src,opening))
        if x[1]=="carry" and planned["carry"]-100<src<=planned["carry"]:
            carry.append((src,opening))
        if x[1]=="place":
            p=dict(source=src,arrival=arrival,usable=arrival+1,
                   opening_mm=opening,force_N=force.tolist())
            place.append(p)
            if min(force)>2:
                bilateral=p
                break
    # A phase reference is frozen by the first received placement packet.
    # With constant delivery delay every collected reference must already
    # have arrived; never use a later sample to reconstruct it.
    if place:
        assert all(src+d.DELAY<place[0]["usable"] for src,_ in lift+carry)
    return dict(lift=reference(lift),carry=reference(carry),place=place,event=bilateral)


def chronology(ref,place,event,deadline,existing,level,stock_abort=None):
    if ref is None:
        return dict(category="missing_ref",first=None,prev=None)
    if not place:
        return dict(category="no_observation",first=None,prev=None)
    prev=None
    for p in place:
        closure=ref-p["opening_mm"]
        if closure>=level:
            lead=2*(deadline+1-p["usable"])
            return dict(category=("earlier" if event and p["usable"]<event["usable"] else
                                  "same" if event else "no_bilateral_qualifies"),
                        first=p,prev=prev,closure_mm=closure,
                        unbounded_first=(prev is None),
                        observed_interval_ms=2*(p["source"]-prev["source"]) if prev else None,
                        lead_ms=lead,vs_bilateral_ms=2*(event["usable"]-p["usable"]) if event else None,
                        vs_existing_ms=lead-existing if existing is not None else None,
                        vs_stock_abort_ms=2*(stock_abort-p["usable"]) if stock_abort is not None else None)
        prev=p
    return dict(category="no_prior" if event else "no_bilateral_no_qualifying",first=None,prev=prev)


def packet_score(row,lane,base,keep,noise,gap,trace,planned,end,stock_abort=None):
    deadline=planned["place"]
    if lane.startswith("carry_"):
        mask,deleted=carry_mask(trace,keep,planned["carry"],lane)
        original=base["0"]
        assert all(mask[j]==keep[j] for j,x in enumerate(trace) if x[1]=="place")
    else:
        mask=w.mask(trace,keep,deadline,int(lane));deleted=[];original=base[lane]
    packet=collect_packets(trace,mask,noise,gap,planned,end)
    event=packet["event"]
    if (event or {}).get("usable")!=w.bilateral(trace,mask,noise,end):
        raise ValueError("bilateral timing drift")
    gap1=w.b.detect(trace,mask,noise,end,1)
    gaplead=2*(deadline+1-gap1["usable"]) if gap1 else None
    if gaplead!=original["gap1"]:
        raise ValueError("gap1 parity")
    if event:
        event["lead_ms"]=2*(deadline+1-event["usable"])
        event["supplement"]=gaplead is None or event["lead_ms"]>gaplead
        assert original["bilateral"]==max(event["lead_ms"],gaplead or 0)
    packet.update(deleted_sources=deleted,existing_lead_ms=original["bilateral"])
    carry=packet["carry"]["ref_mm"];lift=packet["lift"]["ref_mm"]
    packet["reference_fallback"]="carry" if carry is not None else "lift" if lift is not None else "missing"
    packet["levels"]={str(l):chronology(carry,packet["place"],event,deadline,original["bilateral"],l,stock_abort)
                      for l in LEVELS}
    packet["fallback_levels"]={str(l):chronology(carry if carry is not None else lift,
                             packet["place"],event,deadline,original["bilateral"],l,stock_abort) for l in LEVELS}
    return packet


def score(row):
    base=w.evaluate(row)
    if base["group"] in ("early","reject"):
        return dict(args=row["args"],group=base["group"],actual=base["actual"])
    r=row["runs"][0]; info=r["intervention"];planned=info["planned"]
    end=min(planned["place"],info["abort"]["step"]-1) if info["abort"] else planned["place"]
    keep,noise,gap=d.n.v.channel(row["args"])
    trace=r["telemetry"]["trace"]
    stock_abort=info["abort"]["step"] if info["abort"] else None
    lanes={k:packet_score(row,k,base,keep,noise,gap,trace,planned,end,stock_abort) for k in LANES}
    for k in ("carry_early","carry_late"):
        assert lanes[k]["event"]==lanes["0"]["event"]
        assert lanes[k]["place"]==lanes["0"]["place"]
        assert lanes[k]["existing_lead_ms"]==lanes["0"]["existing_lead_ms"]
    return dict(args=row["args"],group=base["group"],actual=base["actual"],lanes=lanes)


def desc(vals):
    vals=[v for v in vals if v is not None]
    return dict(n=len(vals),range=[min(vals),max(vals)] if vals else None,
                median=float(np.median(vals)) if vals else None)


def summary_group(rows,lane,subset,fallback=False):
    packets=[x["lanes"][lane] for x in rows]
    if subset=="supplement":
        packets=[p for p in packets if p["event"] and p["event"]["supplement"]]
    stats=dict(n=len(packets),bilateral=sum(p["event"] is not None for p in packets),
               supplement=sum(bool(p["event"] and p["event"]["supplement"]) for p in packets),
               no_bilateral=sum(p["event"] is None for p in packets),
               carry_valid=sum(p["carry"]["ref_mm"] is not None for p in packets),
               lift_fallback=sum(p["reference_fallback"]=="lift" for p in packets),
               neither=sum(p["reference_fallback"]=="missing" for p in packets),levels={})
    for level in LEVELS:
        z=[p["fallback_levels" if fallback else "levels"][str(level)] for p in packets]
        cats=Counter(v["category"] for v in z); hits=[v for v in z if v["first"]]
        vs=[v["vs_existing_ms"] for v in hits if v["vs_existing_ms"] is not None]
        stats["levels"][str(level)]=dict(categories=dict(cats),
                 any_qualifying=len(hits),unbounded_first=sum(v["unbounded_first"] for v in hits),
                 observed_bracket_ms=desc([v["observed_interval_ms"] for v in hits]),
                 bilateral_advance_ms=desc([v["vs_bilateral_ms"] for v in hits if
                                           v["category"]=="earlier"]),
                 earlier60_bilateral=sum(v["category"]=="earlier" and v["vs_bilateral_ms"]>=60 for v in hits),
                 earlier_existing=sum(v>0 for v in vs),earlier60_existing=sum(v>=60 for v in vs),
                 same_existing=sum(v==0 for v in vs),later_existing=sum(v<0 for v in vs),
                 qualifies_without_existing=sum(v["vs_existing_ms"] is None for v in hits),
                 earlier_stock_abort=sum(v["vs_stock_abort_ms"] is not None and v["vs_stock_abort_ms"]>0 for v in hits),
                 earlier60_stock_abort=sum(v["vs_stock_abort_ms"] is not None and v["vs_stock_abort_ms"]>=60 for v in hits),
                 stock_abort_advance_ms=desc([v["vs_stock_abort_ms"] for v in hits]),
                 lead_ms=desc([v["lead_ms"] for v in hits]),
                 existing_advance_ms=desc(vs))
    return stats


def summarize(rows,expected):
    keys=[tuple(x["args"]) for x in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=set(expected):
        raise ValueError("cohort mismatch")
    cases=[score(x) for x in sorted(rows,key=lambda x:x["args"])]
    groups={g:[x for x in cases if x["group"]==g] for g in ("failed","released","alarm","reject","early")}
    return dict(actual=sum(x["actual"] for x in cases),groups={g:len(v) for g,v in groups.items()},
                lanes={lane:{subset:{g:summary_group(groups[g],lane,subset) for g in ("failed","released","alarm")}
                             for subset in ("all","supplement")} for lane in LANES},
                fallback={lane:{subset:{g:summary_group(groups[g],lane,subset,True) for g in ("failed","released","alarm")}
                             for subset in ("all","supplement")} for lane in LANES if lane.startswith("carry_")},
                cases=cases)


def read(root):
    return [x for p in sorted(root.glob("[0-9][0-9][0-9].xz"))
            for x in json.loads(lzma.decompress(p.read_bytes()))]


def history(root):
    old=[];rows=[]
    for split in ("dev","holdout"):
        rows.extend(read(root/split))
        old.extend(json.loads(lzma.decompress((root/split/"cases.json.xz").read_bytes())))
    expected=[tuple(x["args"]) for x in old]
    result=summarize(rows,expected);lookup={tuple(x["args"]):x for x in old}
    for x in result["cases"]:
        ref=lookup[tuple(x["args"])]
        assert x["group"]==ref["group"] and x["actual"]==ref["actual"]
        if x["group"] in ("early","reject"):
            continue
        for lane in LANES[:4]:
            a=x["lanes"][lane];b=ref[lane]
            assert bool(a["event"])==bool(b["event"])
            assert a["existing_lead_ms"]==b["bilateral"]
            if a["event"]:
                for k in ("source","arrival","usable","lead_ms","supplement","opening_mm","force_N"):
                    assert a["event"][k]==b["event"][k]
                for n,k in (("carry","carry_late200"),("lift","lift100")):
                    assert a[n]["packets"]==b["event"]["references"][k]["packets"]
                    assert a[n]["ref_mm"]==b["event"]["references"][k]["ref_mm"]
    return result


def collect(task):
    path,args=task
    rows=[d.simulate(x) for x in args]
    for r in rows:score(r)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(d.c.canonical(rows),preset=4));tmp.replace(path)
    print(path.name,"complete",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",required=True,choices=(*SIZES,"history"))
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.split=="history":
        if a.read is None:parser.error("--read verified alpha.34 archive")
        result=history(a.read)
    else:
        expected=jobs(a.split);source=a.read or a.out
        if a.read is None:
            tasks=[(source/f"{i:03}.xz",expected[i:i+8]) for i in range(0,len(expected),8)]
            with ProcessPoolExecutor(max_workers=a.workers,max_tasks_per_child=1) as pool:
                list(pool.map(collect,[task for task in tasks if not task[0].exists()]))
        result=summarize(read(source),expected)
    cases=result.pop("cases")
    (a.out/"cases.json.xz").write_bytes(lzma.compress(d.c.canonical(cases),preset=4))
    d.f.live.m.write(a.out/"summary.json",result)


if __name__=="__main__":
    main()
