"""Depth-selected pressure cells on a simulated two-object weighing bench."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import weighing_area as w

v, r = w.v, w.r
ROOT = Path("experiments/segmented_scale")
SEEDS = {"dev": range(9841000,9841004), "holdout": range(9840100,9840112)}
ITEMS = {"dev": (("box",32,42),("box",46,52),("cylinder",42,50)),
         "holdout": (("box",34,43),("box",43,50),("box",50,58),
                     ("cylinder",40,48),("cylinder",48,54))}
SCENES = ("clear","near","far")
GRIDS = (1,4,8,16)
MODES = ("whole","grid4","grid8","grid16","shifted")


def jobs(split):
    return [(split,s,width,h,k,m,scene) for k in SEEDS[split] for s,width,h in ITEMS[split]
            for m in (135,155) for scene in SCENES]


def bench(args):
    _,shape,width,h,k,mass,scene = args
    rng = np.random.default_rng([984,k,width,h])
    x,y = np.asarray(v.CAM[:2])+rng.uniform(-.004,.004,2)
    yaw = rng.uniform(-18,18)
    size = ([width]*2+[h] if shape=="box" else [width,h])
    dims = " ".join(str(d/2000) for d in size)
    extra = ""
    if scene!="clear":
        xx = v.CAM[0]+(.041 if scene=="near" else .051)
        yy = v.CAM[1]+rng.uniform(-.006,.006)
        extra = f"""<body pos="{xx} {yy} .011"><freejoint/>
        <geom type="cylinder" size=".006 .009" mass=".02" name="other"/></body>"""
    return mj.MjModel.from_xml_string(f"""<mujoco>
    <visual><global offwidth="320" offheight="320"/></visual>
    <worldbody><geom name="desk" type="box" pos=".39 -.12 -.035" size=".49 .43 .035"/>
    <camera name="overhead" pos="{v.CAM[0]} {v.CAM[1]} {v.CAM[2]}" fovy="{v.FOV}"/>
    <body pos="{x} {y} {h/2000+.002}" euler="0 0 {yaw}"><freejoint/>
    <geom name="target" type="{shape}" size="{dims}" mass="{mass/1000}"/></body>
    {extra}</worldbody></mujoco>""")


def simulate(args):
    model = bench(args)
    d = mj.MjData(model)
    desk = model.geom("desk").id
    target = model.geom("target").id
    mj.mj_step(model,d,nstep=800)
    with mj.Renderer(model,height=v.PIXELS,width=v.PIXELS) as renderer:
        renderer.enable_depth_rendering()
        renderer.update_scene(d,camera="overhead")
        depth = renderer.render().astype("<f4")
    steps, touching = [],0
    for _ in range(800):
        mj.mj_step(model,d)
        raw = r.sensor.desk_contacts(model,d,desk)
        active = [c.geom for c in d.contact if c.efc_address>=0]
        touching += int(any(desk not in pair for pair in active))
        labels = [int(target in pair) for pair in active if desk in pair]
        steps.append([p+[label] for p,label in zip(raw,labels,strict=True)])
    return dict(args=args,depth=w.codec.encode(depth),contacts=steps,touching=touching)


def component(depth):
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
    return np.stack([pts.min(0),pts.max(0)])


def cells(bounds,offset,n):
    if bounds is None:
        return None
    bounds = np.asarray(bounds)-np.asarray(offset)
    if (bounds.shape!=(2,2) or not np.isfinite(bounds).all() or
            np.any(bounds[0]>=bounds[1]) or np.max(np.abs(bounds))>48):
        return None
    edges = np.linspace(-52,52,n+1)
    chosen = ((edges[1:,None]>=bounds[0]-4)&(edges[:-1,None]<=bounds[1]+4))
    return np.outer(chosen[:,0],chosen[:,1])


def packets(steps,n):
    if len(steps)!=800:
        raise ValueError("incomplete contact log")
    data = np.asarray([p for step in steps for p in step],float).reshape(-1,4)
    if not np.isfinite(data).all() or not np.isin(data[:,3],[0,1]).all():
        raise ValueError("invalid contact")
    xy = 1000*(data[:,:2]-v.CAM[:2])
    ids = np.repeat(np.arange(800),[len(x) for x in steps])//10
    good = (np.abs(xy)<=52).all(axis=1)
    i,j = np.clip(np.floor((xy[good]+52)*n/104).astype(int),0,n-1).T
    loads = np.zeros((80,n,n))
    np.add.at(loads,(ids[good],i,j),data[good,2]/10)
    # Attribution is for independent accounting only.
    target = np.zeros_like(loads)
    np.add.at(target,(ids[good],i,j),data[good,2]*data[good,3]/10)
    full = np.bincount(ids,weights=data[:,2]*data[:,3]/10,minlength=80)
    return loads,target,full


def select(mask,loads,args):
    if mask is None:
        return None
    obs = dict(args=[*args[:5],None,None],scale=loads[:,mask].sum(1))
    return r.table_scale.decide(*r.table_scale.sample(obs,"stress"),800)["light"]


def evaluate(row):
    args = row["args"]
    bounds = component(w.codec.decode(row["depth"]))
    offset = np.random.default_rng([9840,args[4]]).uniform(-1,1,2)
    item = dict(args=args,touching=row["touching"],bounds=None if bounds is None else bounds.tolist())
    for name,n in zip(MODES,(*GRIDS,8),strict=True):
        grid,truth,full = packets(row["contacts"],n)
        mask = cells(bounds,[10,0] if name=="shifted" else offset,n)
        light = select(mask,grid,args)
        z = item[name] = dict(light=light,extra=None,lost=None,cells=0)
        if mask is not None:
            sl = slice(20,70)
            extra = np.mean((grid-truth)[sl,mask].sum(1))
            lost = np.mean(full[sl]-truth[sl,mask].sum(1))
            z.update(extra=float(extra),lost=float(lost),cells=int(mask.sum()))
    return item

def counts(cases,mode):
    z = [x[mode] for x in cases]
    q = r.table_scale.counts([(x["args"][-2],x[mode]["light"]) for x in cases])
    q.update(extra=sum((x["extra"] or 0)>5 for x in z),
             leaked=sum((x["lost"] or 0)>5 and x["light"] is True for x in z),
             mean_cells=float(np.mean([x["cells"] for x in z])))
    return q


def gate(t,n):
    if any(x["grid8"]["heavy_as_light"] or x["grid8"]["leaked"] for x in t.values()):
        return False
    def gain(metric):
        return sum(t[k]["grid8"][metric]-t[k]["whole"][metric] for k in SCENES[1:])
    return (t["clear"]["grid8"]["light"]>=max(n/12,t["clear"]["whole"]["light"])
            and gain("light")>0 and gain("extra")<0)


def analyze(rows,split):
    if [tuple(x["args"]) for x in rows]!=jobs(split):
        raise ValueError("cohort mismatch")
    cases = [evaluate(x) for x in rows]
    totals = {s:{m:counts([x for x in cases if x["args"][-1]==s],m) for m in MODES} for s in SCENES}
    interval = None
    if split=="holdout":
        delta = []
        for k in SEEDS[split]:
            group = [x for x in cases if x["args"][4]==k and x["args"][-1]!="clear"]
            delta.append(counts(group,"grid8")["light"]-counts(group,"whole")["light"])
        draws = np.random.default_rng(984).integers(12,size=(10000,12))
        interval = np.quantile(np.asarray(delta)[draws].sum(1),[.025,.975]).tolist()
    return dict(cases=cases,totals=totals,passed=gate(totals,len(rows)),interval=interval,
                touching=sum(x["touching"]>0 for x in cases))


def smoke(root):
    x = simulate(("dev","box",32,42,9849000,135,"near"))
    steps = x["contacts"]
    raw = [[p[:3] for p in step] for step in steps]
    full = np.array(r.sensor.region_trace(raw)[1])
    for n in GRIDS:
        grid,_,_ = packets(steps,n)
        np.testing.assert_allclose(grid.sum((1,2)),full,rtol=0,atol=1e-8)
    root.mkdir(exist_ok=True,parents=True)
    r.write_json(root/"smoke.json",dict(case=evaluate(x),mean=float(full.mean())))


def collect(job):
    path,args = job
    rows = [simulate(x) for x in args]
    path.write_bytes(lzma.compress(json.dumps(rows,allow_nan=False).encode(),preset=3))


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
            list(pool.map(collect,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    result = analyze(rows,split)
    if opt.action=="verify":
        if result!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        r.write_json(out/"summary.json",result)
    print(split,result["passed"],result["touching"],result["interval"])


if __name__=="__main__":
    main()
