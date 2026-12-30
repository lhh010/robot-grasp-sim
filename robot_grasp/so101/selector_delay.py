"""Stress only the frozen pre-lift selector on archived paired rollouts."""
import argparse
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import prelift_choice as p

LANES = {"base": (40,0),"d60": (60,0),"d80": (80,0),"d100": (100,0),
         "drop1": (40,1),"drop2": (40,2)}


def delivered(trace,end,channel,delay,drop):
    if delay<40 or delay%2 or drop<0:
        raise ValueError("unsupported channel")
    keep,noise,gap = channel
    mask = keep.copy()
    slots = [i for i,row in enumerate(trace) if row[1]=="close" and end-50<row[0]<=end-delay//2]
    if drop:
        mask[slots[-drop:]]=False
    for i,row in enumerate(trace):
        if row[0]+delay//2>end:
            mask[i]=False
    return p.received(trace,end,mask,noise,gap)


def evaluate(path, archived, model):
    row=json.loads(lzma.decompress(path.read_bytes()))
    args=tuple(archived["args"])
    original=p.record(path,args)
    if not original["paired"]:
        if archived["paired"]:
            raise ValueError("unpaired case")
        return original
    r=row["results"]["stock"]["values"][p.t.e.KEY][0]
    trace=r["telemetry"]["trace"]
    end=r["intervention"]["planned"]["close"]
    channel=p.t.d.n.v.channel(args)
    image=p.t.f.a.decode(row["frames"][0])
    result={}
    for name,(ms,drop) in LANES.items():
        packets=delivered(trace,end,channel,ms,drop)
        x=p.features(image,row["decision"]["candidate"],packets)
        mode,pred=p.predict(x,model)
        if name=="base" and (x!=archived["x"] or mode!=archived["choice"]):
            raise ValueError("frozen policy drift")
        result[name]=dict(mode=mode,packets=len(packets),prediction=pred)
    return dict(**original,lanes=result)


def aggregate(rows):
    out={}
    for k in LANES:
        events=[x["lanes"][k] for x in rows]
        changes=[x for x in rows if x["lanes"][k]["mode"]!=x["lanes"]["base"]["mode"]]
        choices=[x[l["mode"]] for x,l in zip(rows,events)]
        out[k]=dict(available=sum(v["packets"]>0 for v in events),
                    early=sum(v["mode"]=="early" for v in events),
                    changed=len(changes),missing_changes=sum(not x["lanes"][k]["packets"] for x in changes),
                    lost=sum(x["stock"]["success"] and not y["success"] for x,y in zip(rows,choices)),
                    **{g:sum(y[g] for y in choices) for g in ("success","collision","high","alarm")})
    union={}
    for key,baseline,g in (("lost_vs_model","model","success"),("lost_vs_stock","stock","success"),
                            ("added_collision","stock","collision"),("added_high","stock","high")):
        cases=[]
        for x in rows:
            ref=x[x["lanes"]["base"]["mode"] if baseline=="model" else "stock"]
            bad=[k for k in LANES if k!="base" and
                 (int(x[x["lanes"][k]["mode"]][g])-int(ref[g]))*(1 if g=="success" else -1)<0]
            if bad:
                cases.append(dict(args=x["args"],lanes=bad))
        union[key]=cases
    return dict(n=len(rows),conditions=out,union=union)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    root=p.ROOT/"holdout"
    model=json.loads((p.ROOT/"train/model.json").read_bytes())
    archive=json.loads((root/"summary.json").read_bytes())["cases"]
    if [tuple(x["args"]) for x in archive]!=p.jobs():
        raise ValueError("cohort mismatch")
    cases=[evaluate(root/f"{i:03}.xz",x,model) for i,x in enumerate(archive)]
    results=aggregate([x for x in cases if x["paired"]])
    p.t.d.f.live.m.write(opt.out/"summary.json",dict(**results,cases=cases))
