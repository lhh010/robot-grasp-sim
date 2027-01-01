"""Select rotated pressure cells using depth support along four directions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import segmented_scale as s, grid_rotation as g

v,r = s.v,s.r
ROOT = Path("experiments/contour_cells")
SEEDS = {"dev":range(9871000,9871004),"holdout":range(9870100,9870112)}
ITEMS = {"dev":(("box",33,41),("box",47,52),("cylinder",42,49)),
         "holdout":(("box",34,44),("box",43,51),("box",51,58),
                    ("cylinder",40,48),("cylinder",49,56))}
MODES = ("box","axes","correct","contour")
PITCH = 6.5


def jobs(split):
    return [(split,t,w,h,k,m,c) for k in SEEDS[split] for t,w,h in ITEMS[split]
            for m in (135,155) for c in s.SCENES]


def points_of(depth):
    if (depth.shape!=(v.PIXELS,v.PIXELS) or not np.isfinite(depth).all()
            or np.min(depth)<=0):
        return None
    mask = v.CAM[2]-depth>.005
    mid = v.PIXELS//2
    if not mask[mid,mid]:
        return None
    todo = [(mid,mid)]
    mask[mid,mid] = False
    for y,x in todo:
        if min(y,x)<2 or max(y,x)>=v.PIXELS-2:
            return None
        for i,j in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
            if mask[i,j]:
                mask[i,j] = False
                todo.append((i,j))
    if len(todo)<150:
        return None
    y,x = np.array(todo).T
    pts = 1000*(v.world_xy(x-v.ROI,y-v.ROI,depth[y,x].astype(float))-v.CAM[:2])
    return pts



DIRECTIONS = np.array([[1,0],[0,1],[1,1],[1,-1]],float)
CENTERS = np.stack(np.meshgrid(*[np.arange(16)*6.5-48.75]*2,indexing="ij"),axis=-1)


def mask_for(points,fits,exact=False,axes=False):
    if fits is None or points is None or len(points)==0 or not np.isfinite(points).all():
        return None
    directions = DIRECTIONS[:2] if axes else DIRECTIONS
    cell = CENTERS@directions.T
    width = np.abs(directions).sum(1)
    radius = 3.25*width
    error = 0 if exact else g.slack(points)*np.linalg.norm(directions,axis=1)
    mask = np.zeros((16,16),bool)
    for angle,lo,hi in fits:
        projection = points@(g.rotation(angle)@directions.T)
        offset = ((np.array(hi)+lo)/2)@directions.T
        bound = 3*width+((np.array(hi)-lo)/2)@np.abs(directions).T
        low = (projection-error).min(0)-offset-bound
        high = (projection+error).max(0)-offset+bound
        if (low[:2]<-52).any() or (high[:2]>52).any():
            return None
        mask |= ((cell+radius>=low)&(cell-radius<=high)).all(axis=2)
    return mask


def evaluate(row,device):
    depth = s.w.codec.decode(row["depth"])
    points = points_of(depth)
    bounds = s.component(depth)
    if points is not None and not np.array_equal(bounds,np.stack([points.min(0),points.max(0)])):
        raise ValueError("different foreground")
    origin,angle = device["origin"],device["angle"]
    rot = g.rotation(angle)
    steps = []
    for step in row["contacts"]:
        contacts = np.array(step,dtype=float).reshape(-1,4)
        contacts[:,:2] = ((contacts[:,:2]-v.CAM[:2])*1000-origin)@rot/1000+v.CAM[:2]
        steps.append(contacts.tolist())
    loads,target,full = s.packets(steps,16)
    fits = device["results"]["calibrated"]
    oracle = mask_for(points,g.exact(origin,angle),True)
    record = dict(args=row["args"],touching=row["touching"])
    masks = dict(box=g.select_region(bounds,fits),axes=mask_for(points,fits,axes=True),
                 correct=oracle,contour=mask_for(points,fits))
    for m,mask in masks.items():
        if m=="contour":
            record["omitted"] = mask is not None and (oracle is None or bool((oracle&~mask).any()))
        z = record[m] = dict(light=s.select(mask,loads,row["args"]),extra=None,lost=None,cells=0)
        if mask is not None:
            z.update(extra=float(np.mean((loads-target)[20:70,mask].sum(1))),
                     lost=float(np.mean(full[20:70]-target[20:70,mask].sum(1))),cells=int(mask.sum()))
    return record

def gate(devices,t):
    if not all(g.valid_device(x) for x in devices.values()):
        return False
    if any(x["contour"]["heavy_as_light"] or x["contour"]["leaked"] for x in t.values()):
        return False
    return (all(x["contour"]["light"]>=x["box"]["light"] for x in t.values())
            and t["near"]["contour"]["light"]>t["near"]["box"]["light"]
            and t["near"]["contour"]["extra"]<t["near"]["box"]["extra"])


def analyze(rows,split,probe):
    if [tuple(x["args"]) for x in rows]!=jobs(split):
        raise ValueError("incomplete cohort")
    devices = {str(k):g.hardware(probe,k) for k in SEEDS[split]}
    cases = [evaluate(x,devices[str(x["args"][4])]) for x in rows]
    totals = {c:{m:s.counts([x for x in cases if x["args"][-1]==c],m) for m in MODES} for c in s.SCENES}
    interval = None
    if split=="holdout":
        draws = np.random.default_rng(987).integers(12,size=(10000,12))
        interval = {}
        for metric in ("light","extra"):
            delta = []
            for k in SEEDS[split]:
                group = [x for x in cases if x["args"][4]==k and x["args"][-1]=="near"]
                delta.append(s.counts(group,"contour")[metric]-s.counts(group,"box")[metric])
            interval[metric] = np.quantile(np.asarray(delta)[draws].sum(1),[.025,.975]).tolist()
    return dict(cases=cases,devices=devices,totals=totals,passed=gate(devices,totals) and not any(x["omitted"] for x in cases),interval=interval,
                touching=sum(x["touching"]>0 for x in cases))


def smoke(root):
    root.mkdir(exist_ok=True,parents=True)
    probe = json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes()))
    device = g.hardware(probe,9879000)
    if not g.valid_device(device):
        raise ValueError("invalid probe")
    row = s.simulate(("dev","box",33,41,9879000,135,"near"))
    r.write_json(root/"smoke.json",dict(device=device,case=evaluate(row,device)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("smoke","collect","verify"))
    parser.add_argument("--split",choices=tuple(SEEDS),default="dev")
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--workers",type=int,default=4)
    opt = parser.parse_args()
    root,split = opt.root,opt.split
    if opt.action=="smoke":
        smoke(root)
        return
    if split=="holdout" and not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate")
    out = root/split
    if opt.action=="collect":
        out.mkdir(exist_ok=False,parents=True)
        cohort = jobs(split)
        tasks = [(out/f"{i:03}.xz",cohort[i:i+3]) for i in range(0,len(cohort),3)]
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(s.collect,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    result = analyze(rows,split,json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes())))
    if opt.action=="verify":
        if result!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        r.write_json(out/"summary.json",result)
    print(split,result["passed"],result["touching"],result["interval"])


if __name__=="__main__":
    main()
