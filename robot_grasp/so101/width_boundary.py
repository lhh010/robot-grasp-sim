"""Audit requested jaw opening against the sensor-only candidate gate."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import dual_packet_evidence as d
f = d.f
q = f.e.q

WIDTHS = {"dev": (58,59,60), "holdout": (58,59,60,61)}
SEEDS = {"dev": range(8871000,8871002), "holdout": range(8870100,8870112)}
CAP = float(f.vision.MAX_OPEN)
PAD = float(f.vision.ALLOWANCE)


def jobs(split):
    return [(split,s,w,59,k,m) for s in d.c.ARMS for w in WIDTHS[split]
            for k in SEEDS[split] for m in d.MASSES]


def observe(args):
    _,shape,w,h,seed,mass=args
    item=f.vision.Fixture("stop_0",shape,(w,w,h))
    model,data=f.live.begin(item,"90g_mu1.0")
    body=model.geom_bodyid[model.geom("shape").id]
    model.body_inertia[body]*=mass/90
    model.body_mass[body]=mass/1000
    d.mj.mj_setConst(model,data)
    with d.mj.Renderer(model,height=f.vision.PIXELS,width=f.vision.PIXELS) as rr:
        obs,exposures,_=f.live.observe(item,seed,0,"clean",model,data,rr)
    frames,_=f.a.frames_of(obs,exposures,"clean",0)
    return np.stack(frames)


def decompose(candidate):
    raw = float(candidate["raw_span_m"])
    expanded = float(candidate["pixel_expanded_span_m"])
    request = float(candidate["requested_open_m"])
    if not np.isfinite([raw,expanded,request]).all() or expanded < raw:
        raise ValueError("invalid span")
    if abs(request-expanded-PAD)>1e-12 or bool(candidate["width_pass"]) != (request<=CAP):
        raise ValueError("request parity")
    return dict(yaw_deg=float(candidate["yaw_deg"]),raw_mm=raw*1000,
                compensation_mm=(expanded-raw)*1000,allowance_mm=PAD*1000,
                request_mm=request*1000,margin_mm=(CAP-request)*1000,
                raw_fits=raw+PAD<=CAP,accepted=request<=CAP)


def inspect_image(image):
    original = f.vision.propose(image)
    oriented, info = q.contour_plan(image,original)
    axes = [decompose(x) for x in oriented["plans"].get("oriented",[])]
    index, candidate = q.selected(oriented)
    if candidate != f.e.proposal(image):
        raise ValueError("online proposal drift")
    return dict(hash=f.a.sha(image),status=original["status"],reason=info["reason"],
                axes=axes,selected=index,margin_mm=max((x["margin_mm"] for x in axes),default=None))


def diagnose(frames):
    strict, edge = f.a.observe_plan(frames)
    plan, reason = f.fresh(edge,frames[edge["frame"]])
    image = edge["image"] if plan is None else plan["image"]
    report = inspect_image(image)
    axes = report["axes"]
    accepted = reason=="complete" and plan["frame"]==0
    if accepted:
        category = "accepted"
    elif reason != "missing_proposal":
        category = "late" if reason=="complete" else reason
    elif not axes:
        category = report["status"]
    elif any(x["accepted"] for x in axes):
        raise ValueError("online rejection despite width pass")
    else:
        category = "compensation" if any(x["raw_fits"] for x in axes) else "raw_plus_pad"
    return dict(category=category,accepted=accepted,reason=reason,frame=edge["frame"],
                strict=strict["candidate"] is not None,decision=report,
                frames=[inspect_image(x) for x in frames])

def collect(task):
    path, args = task
    frames = observe(args)
    diagnose(frames)
    np.savez_compressed(path,frames=frames,args=json.dumps(args),hashes=[f.a.sha(x) for x in frames])


def summarize(root,split):
    cases = []
    seen = {}
    for i,args in enumerate(jobs(split)):
        with np.load(root/f"{i:03}.npz",allow_pickle=False) as z:
            frames = z["frames"]
            if tuple(json.loads(str(z["args"]))) != args or z["hashes"].tolist()!=[f.a.sha(x) for x in frames]:
                raise ValueError("archive mismatch")
            x = dict(args=args,**diagnose(frames))
        cases.append(x)
        _,s,w,_,k,m = args
        seen[s,k,m,w] = int(x["accepted"])
    groups = {}
    seeds = SEEDS[split]
    ix = np.random.default_rng(887).integers(len(seeds),size=(10000,len(seeds)))
    for s in d.c.ARMS:
        counts = {}
        for w in WIDTHS[split]:
            subset = [x for x in cases if x["args"][1:3]==(s,w)]
            margins = [x["decision"]["margin_mm"] for x in subset if x["decision"]["margin_mm"] is not None]
            counts[str(w)] = dict(n=len(subset),categories=Counter(x["category"] for x in subset),
                                  margin_mm=[min(margins),max(margins)] if margins else None)
        diff = np.array([sum(seen[s,k,m,60]-seen[s,k,m,59] for m in d.MASSES) for k in seeds])
        reverse = sum(seen[s,k,m,w]>seen[s,k,m,w-1] for k in seeds for m in d.MASSES
                      for w in WIDTHS[split][1:])
        groups[s] = dict(counts=counts,reverse=reverse,delta=int(diff.sum()),
                         delta95=np.quantile(diff[ix].sum(1),[.025,.975]).tolist())
    return dict(groups=groups,cases=cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=WIDTHS,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if not a.read:
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(collect,[(a.out/f"{i:03}.npz",job) for i,job in enumerate(jobs(a.split))]))
    d.f.live.m.write(a.out/"summary.json",summarize(a.read or a.out,a.split))
