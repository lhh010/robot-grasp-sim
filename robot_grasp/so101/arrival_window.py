"""Compare fixed source and arrival windows under matched selection delays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import selector_delay as s

p = s.p
DELAYS = (40,60,80,100)
SIZES = ((38,39),(45,46),(52,53),(58,59))


def jobs():
    return [("holdout",shape,w,h,k,m) for shape in p.t.d.c.ARMS for w,h in SIZES
            for k in range(8950100,8950106) for m in p.t.d.MASSES]


def arrivals(trace,end,channel,ms):
    keep,noise,gap=channel
    packets=[]
    for i,row in enumerate(trace):
        arrival=row[0]+ms//2
        if arrival>end:
            break
        if arrival>end-50 and row[1]=="close" and keep[i]:
            left,right=np.maximum(0,np.asarray(row[2:4])+noise[i])
            packets.append([.5*(left+right),abs(left-right),row[5]+gap[i]])
    return packets


def evaluate(path,args,model):
    case=p.record(path,args)
    if not case["paired"]:
        return case
    row=json.loads(lzma.decompress(path.read_bytes()))
    r=row["results"]["stock"]["values"][p.t.e.KEY][0]
    end=r["intervention"]["planned"]["close"]
    trace=r["telemetry"]["trace"]
    image=p.t.f.a.decode(row["frames"][0])
    channel=p.t.d.n.v.channel(args)
    case["windows"]={}
    for ms in DELAYS:
        old=s.delivered(trace,end,channel,ms,0)
        new=arrivals(trace,end,channel,ms)
        if old and new[-len(old):]!=old:
            raise ValueError("source packets not retained")
        for name,packets in (("source",old),("arrival",new)):
            x=p.features(image,row["decision"]["candidate"],packets)
            mode,pred=p.predict(x,model)
            case["windows"][name+str(ms)]=dict(mode=mode,packets=len(packets),features=x,pred=pred)
    return case


def selected(x,k):
    return x["stock"] if k=="stock" else x[x["windows"][k]["mode"]]


def summarize(cases):
    rows=[x for x in cases if x["paired"]]
    stats={}
    for k in [name+str(ms) for ms in DELAYS for name in ("source","arrival")]:
        outcomes=[selected(x,k) for x in rows]
        stats[k]=dict(coverage=sum(x["windows"][k]["packets"]>0 for x in rows),
                      early=sum(x["windows"][k]["mode"]=="early" for x in rows),
                      peak=max((z["peak"] for z in outcomes),default=None),
                      **{g:sum(z[g] for z in outcomes) for g in p.TARGETS})
    union={}
    for ref in ("source","stock"):
        for g in p.TARGETS:
            worse=[]
            for x in rows:
                delays=[]
                for ms in DELAYS:
                    base=selected(x,ref+str(ms) if ref=="source" else ref)
                    new=selected(x,"arrival"+str(ms))
                    if (int(new[g])-int(base[g]))*(1 if g=="success" else -1)<0:
                        delays.append(ms)
                if delays:
                    worse.append(dict(args=x["args"],delays=delays))
            union[ref+"_"+g]=worse
    seeds=sorted({x["args"][4] for x in cases})
    ix=np.random.default_rng(895).integers(len(seeds),size=(10000,len(seeds)))
    intervals={}
    for g in p.TARGETS:
        diff=np.array([sum(int(selected(x,"arrival100")[g])-int(selected(x,"source100")[g])
                           for x in rows if x["args"][4]==k) for k in seeds])
        intervals[g]=np.quantile(diff[ix].sum(1),[.025,.975]).tolist()
    return dict(n=len(cases),paired=len(rows),stats=stats,union=union,delta95=intervals,cases=cases)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--split",choices=("history","holdout"),required=True)
    parser.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    model=json.loads((p.ROOT/"train/model.json").read_bytes())
    history=a.split=="history"
    src=p.ROOT/"holdout" if history else a.read or a.out
    tasks=[(src/f"{i:03}.xz",job) for i,job in enumerate(p.jobs() if history else jobs())]
    if not history and not a.read:
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(p.t.collect,tasks))
    cases=[evaluate(path,args,model) for path,args in tasks]
    if history:
        prev=json.loads(Path("experiments/selector_delay/summary.json").read_bytes())["cases"]
        for x,y in zip(cases,prev,strict=True):
            if tuple(x["args"])!=tuple(y["args"]):
                raise ValueError("archive ordering")
            if x["paired"]:
                for ms in DELAYS:
                    z=x["windows"]["source"+str(ms)]
                    old=y["lanes"]["base" if ms==40 else "d"+str(ms)]
                    if z["mode"]!=old["mode"] or z["packets"]!=old["packets"]:
                        raise ValueError("source parity")
    p.t.d.f.live.m.write(a.out/"summary.json",summarize(cases))
