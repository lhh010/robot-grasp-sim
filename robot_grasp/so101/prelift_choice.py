"""Offline policy selection from paired simulated early-grip outcomes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import grip_transfer as t

ROOT = Path("experiments/prelift_choice")
MODES = ("stock","early")
TARGETS = ("success","collision","high")
FEATURES = ("request_mm","height_mm","fill","cos_2yaw","sin_2yaw",
            "mean_force","force_imbalance","median_gap","gap_change")
SEEDS = range(8930100,8930108)


def jobs():
    return [("holdout",s,w,h,k,m) for s in t.d.c.ARMS
            for w,h in ((37,39),(45,46),(51,52),(57,58)) for k in SEEDS for m in t.d.MASSES]


def received(trace, end, keep, noise, gap):
    values = []
    for i,p in enumerate(trace):
        if p[0]+t.d.DELAY>end:
            break
        if keep[i] and p[1]=="close" and p[0]>end-50:
            left,right = np.maximum(0,np.asarray(p[2:4])+noise[i])
            values.append([.5*(left+right),abs(left-right),p[5]+gap[i]])
    return values


def features(image, candidate, values):
    if not values:
        return None
    v = t.f.vision
    theta = np.deg2rad(candidate["yaw_deg"])
    roi = image[v.ROI:-v.ROI,v.ROI:-v.ROI]
    y,x = np.nonzero(v.CAM[2]-roi>.005)
    xy = v.world_xy(x,y,roi[y,x].astype(float))
    axes = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    area = np.prod(np.ptp(xy@axes,axis=0))
    height = 2*candidate["tcp_z_guess_m"]
    pitch = (v.CAM[2]-height)/v.FOCAL
    if not area>0:
        return None
    force,diff,aperture = np.asarray(values).T
    out = [1000*candidate["requested_open_m"],1000*height,len(x)*pitch**2/area,
           np.cos(2*theta),np.sin(2*theta),np.mean(force),np.mean(diff),
           np.median(aperture),aperture[-1]-aperture[0]]
    return np.asarray(out).tolist() if np.isfinite(out).all() else None


def record(path,args):
    row=json.loads(lzma.decompress(path.read_bytes()))
    pair=t.pair(row,args)
    if "stock" not in pair:
        return dict(args=args,paired=False)
    # The sensor simulator consumes the scene key. The predictor only gets delivered values.
    channel=t.d.n.v.channel(args)
    packets=[]
    for m in MODES:
        r=row["results"][m]["values"][t.e.KEY][0]
        packets.append(received(r["telemetry"]["trace"],r["intervention"]["planned"]["close"],*channel))
        pair[m]["high"]=bool(pair[m]["peak"]>10)
    if packets[0]!=packets[1]:
        raise ValueError("pre-lift channel differs")
    image=t.f.a.decode(row["frames"][0])
    x=features(image,row["decision"]["candidate"],packets[0])
    return dict(**pair,paired=True,x=x,packets=len(packets[0]))


def logistic(z):
    return np.exp(-np.logaddexp(0.,-z))


def fit(x, y):
    a=np.column_stack([np.ones(len(x)),x])
    w=np.zeros(a.shape[1])
    penalty=np.diag([0.]+[4.]*x.shape[1])
    def cost(beta):
        z=a@beta
        return (np.logaddexp(0.,z)-y*z).sum()+.5*beta@penalty@beta+np.logaddexp(0.,beta[0])-.5*beta[0]
    for _ in range(40):
        p=logistic(a@w)
        grad=a.T@(p-y)+penalty@w
        hess=(a.T*(p*(1-p)))@a+penalty
        intercept=logistic(w[0])
        grad[0]+=intercept-.5
        hess[0,0]+=intercept*(1-intercept)
        step=np.linalg.solve(hess,grad)
        scale=1.
        while scale>1e-8 and cost(w-scale*step)>cost(w):
            scale*=.5
        w-=scale*step
    return w.tolist()


def train():
    rows=[]
    for split in ("dev","holdout"):
        root=Path("experiments/grip_transfer")/split
        rows.extend(record(root/f"{i:03}.xz",args) for i,args in enumerate(t.jobs(split)))
    usable=[r for r in rows if r["paired"] and r["x"] is not None]
    x=np.array([r["x"] for r in usable])
    mean=x.mean(0)
    std=np.maximum(x.std(0),1e-8)
    weights={}
    for mode in MODES:
        weights[mode]={}
        for label in TARGETS:
            y=np.array([r[mode][label] for r in usable],float)
            weights[mode][label]=dict(rate=float(y.mean()),coef=fit((x-mean)/std,y))
    return dict(features=list(FEATURES),n=len(rows),usable=len(usable),mean=mean.tolist(),
                std=std.tolist(),weights=weights)


def choose(p):
    a,b=p["stock"],p["early"]
    if b["collision"]>a["collision"] or b["high"]>a["high"]:
        return "stock"
    def value(z):
        return z["success"]-2*z["collision"]-z["high"]
    return "early" if value(b)-.05>value(a) else "stock"


def predict(x,model):
    if x is None:
        return "stock",None
    if model["features"]!=list(FEATURES):
        raise ValueError("wrong feature schema")
    z=np.r_[1.,(np.array(x)-model["mean"])/model["std"]]
    p={m:{k:float(logistic(z@model["weights"][m][k]["coef"])) for k in TARGETS} for m in MODES}
    return choose(p),p


def report(rows):
    result=dict(n=len(rows))
    for policy in (*MODES,"learned"):
        chosen=[x["choice"] if policy=="learned" else policy for x in rows]
        outcomes=[x[m] for x,m in zip(rows,chosen)]
        r=dict(early=chosen.count("early"),peak=max((v["peak"] for v in outcomes),default=None),
               saved=sum(v["success"] and not x["stock"]["success"] for x,v in zip(rows,outcomes)),
               lost=sum(not v["success"] and x["stock"]["success"] for x,v in zip(rows,outcomes)))
        seeds=sorted({x["args"][4] for x in rows})
        if seeds:
            ix=np.random.default_rng(893).integers(len(seeds),size=(10000,len(seeds)))
            for k in (*TARGETS,"alarm","released"):
                counts=np.array([sum(int(v[k])-int(x["stock"][k]) for x,v in zip(rows,outcomes)
                                     if x["args"][4]==s) for s in seeds])
                r[k]=sum(v[k] for v in outcomes)
                r[k+"_delta95"]=np.quantile(counts[ix].sum(1),[.025,.975]).tolist()
        result[policy]=r
    return result


def summarize(records,model):
    rows=[r for r in records if r["paired"]]
    for r in rows:
        r["choice"],r["pred"]=predict(r["x"],model)
    available=[r for r in rows if r["pred"] is not None]
    calibration={}
    if available:
        for m in MODES:
            scores=calibration[m]={}
            for k in TARGETS:
                truth=np.array([r[m][k] for r in available],float)
                p=np.array([r["pred"][m][k] for r in available])
                base=model["weights"][m][k]["rate"]
                scores[k]=dict(mean=float(p.mean()),actual=float(truth.mean()),
                               brier=float(np.mean((p-truth)**2)),constant=float(np.mean((base-truth)**2)))
    groups={f"{s}_{m}":report([x for x in rows if x["args"][1]==s and x["args"][-1]==m])
            for s in t.d.c.ARMS for m in t.d.MASSES}
    return dict(n=len(records),available=len(available),predictions=calibration,total=report(rows),
                groups=groups,cases=records)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("train","holdout"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--model",type=Path,default=ROOT/"train/model.json")
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    write=t.d.f.live.m.write
    if a.split=="train":
        write(a.out/"model.json",train())
    else:
        model=json.loads(a.model.read_bytes())
        tasks=[((a.read or a.out)/f"{i:03}.xz",job) for i,job in enumerate(jobs())]
        if not a.read:
            with ProcessPoolExecutor(a.workers) as pool:
                list(pool.map(t.collect,tasks))
        write(a.out/"summary.json",summarize([record(*task) for task in tasks],model))
