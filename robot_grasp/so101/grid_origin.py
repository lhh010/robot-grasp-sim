"""Estimate an axis-aligned pressure grid origin with independent sphere contacts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import segmented_scale as s, square_calibration as sq

v,r = s.v,s.r
ROOT = Path("experiments/grid_origin")
SEEDS = {"dev":range(9851000,9851004),"holdout":range(9850100,9850112)}
ITEMS = {"dev":(("box",33,43),("box",47,54),("cylinder",41,49)),
         "holdout":(("box",35,44),("box",44,51),("box",49,56),
                    ("cylinder",39,47),("cylinder",47,53))}
MODES = ("whole","correct","stale","calibrated","jump","missing")
PITCH = 6.5


def jobs(split):
    return [(split,t,w,h,k,m,c) for k in SEEDS[split] for t,w,h in ITEMS[split]
            for m in (135,155) for c in s.SCENES]


def positions():
    for i in range(13):
        yield np.array([i-6,(5*i)%13-6])


def scan():
    m = mj.MjModel.from_xml_string(f"""<mujoco><visual><global offwidth="320" offheight="320"/></visual>
    <worldbody><geom name="desk" type="box" pos=".39 -.12 -.035" size=".49 .43 .035"/>
    <camera name="overhead" pos="{v.CAM[0]} {v.CAM[1]} {v.CAM[2]}" fovy="{v.FOV}"/>
    <body><freejoint/><geom type="sphere" size=".01" mass=".1"/></body></worldbody></mujoco>""")
    d = mj.MjData(m)
    rows = []
    with mj.Renderer(m,height=v.PIXELS,width=v.PIXELS) as rr:
        rr.enable_depth_rendering()
        for offset in positions():
            mj.mj_resetData(m,d)
            d.qpos[:3] = (*(np.asarray(v.CAM[:2])+offset/1000),.011)
            mj.mj_step(m,d,nstep=250)
            loads=[]
            for _ in range(50):
                mj.mj_step(m,d)
                loads.append(r.sensor.desk_contacts(m,d,m.geom("desk").id))
            rr.update_scene(d,camera="overhead")
            depth=rr.render().astype("<f4",copy=True)
            rows.append(dict(contacts=loads,frame=s.w.codec.encode(depth)))
    return rows


def locate(observations):
    if len(observations)!=13:
        return None
    lower,upper = np.full(2,-np.inf),np.full(2,np.inf)
    for xy,cell,force in observations:
        xy,cell = np.asarray(xy),np.asarray(cell)
        if (xy.shape!=(2,) or cell.shape!=(2,) or force is None or
                not np.isfinite([xy,cell]).all() or not 80<=force<=120 or
                (cell<0).any() or (cell>=16).any() or not np.equal(cell,np.floor(cell)).all()):
            return None
        base = xy+52-cell*PITCH
        lower = np.maximum(lower,base-PITCH-.75)
        upper = np.minimum(upper,base+.75)
    if (upper<lower).any() or (upper-lower>2.5).any():
        return None
    return [((lower+upper)/2).tolist(),((upper-lower)/2).tolist()]


def hardware(probe,k):
    rng = np.random.default_rng([9850,k])
    origin = rng.uniform(-5,5,2)
    stale = origin+10*rng.choice([-1,1],2)
    samples = []
    for row in probe:
        xy = sq.center(s.w.codec.decode(row["frame"]))+rng.uniform(-.25,.25,2)
        points = np.asarray([p for t in row["contacts"] for p in t])
        ids = np.floor(((points[:,:2]-v.CAM[:2])*1000-origin+52)/PITCH).astype(int)
        load = np.zeros((16,16))
        np.add.at(load,tuple(ids.T),points[:,2]/len(row["contacts"]))
        cell = np.unravel_index(load.argmax(),load.shape)
        samples.append([xy.tolist(),[int(i) for i in cell],float(load[cell]+rng.normal(0,2))])
    x,c,f = samples[0]
    results = {"calibrated":locate(samples),
               "jump":locate([(x,[c[0]+2,c[1]],f)]+samples[1:]),
               "missing":locate([(x,c,None)]+samples[1:])}
    return dict(origin=origin.tolist(),stale=stale.tolist(),samples=samples,results=results)


def select_region(bounds,estimate):
    if estimate is None or bounds is None:
        return None
    center,error = np.asarray(estimate)
    if not np.isfinite(estimate).all() or np.any(error<0):
        return None
    relative = bounds-center
    expansion = 3+error
    if np.any(np.abs(relative)+expansion>52):
        return None
    edges = np.linspace(-52,52,17)
    keep = (edges[1:,None]>=relative[0]-expansion)&(edges[:-1,None]<=relative[1]+expansion)
    return np.outer(keep[:,0],keep[:,1])


def evaluate(row,device):
    bounds = s.component(s.w.codec.decode(row["depth"]))
    steps = [[[x-device["origin"][0]/1000,y-device["origin"][1]/1000,f,t]
              for x,y,f,t in step] for step in row["contacts"]]
    loads,target,full = s.packets(steps,16)
    record = dict(args=row["args"],touching=row["touching"])
    for m in MODES:
        if m=="whole":
            mask = np.ones((16,16),bool)
        elif m in ("correct","stale"):
            mask = s.cells(bounds,device["origin" if m=="correct" else "stale"],16)
        else:
            mask = select_region(bounds,device["results"][m])
        z = record[m] = dict(light=s.select(mask,loads,row["args"]),extra=None,lost=None,cells=0)
        if mask is not None:
            z.update(extra=float(np.mean((loads-target)[20:70,mask].sum(1))),
                     lost=float(np.mean(full[20:70]-target[20:70,mask].sum(1))),cells=int(mask.sum()))
    return record

def valid_device(device):
    z = device["results"]
    if z["jump"] is not None or z["missing"] is not None or z["calibrated"] is None:
        return False
    center,error = np.array(z["calibrated"])
    return bool((np.abs(center-device["origin"])<=error).all())


def gate(devices,totals):
    if not all(valid_device(x) for x in devices.values()):
        return False
    for t in totals.values():
        if any(t[m]["heavy_as_light"] or t[m]["leaked"] for m in ("correct","calibrated")):
            return False
    def cover(m):
        return sum(totals[k][m]["light"] for k in s.SCENES[1:])
    return cover("calibrated")>=.9*cover("correct") and cover("calibrated")>cover("whole")


def analyze(rows,split,probe):
    if [tuple(x["args"]) for x in rows]!=jobs(split):
        raise ValueError("incomplete cohort")
    devices = {str(k):hardware(probe,k) for k in SEEDS[split]}
    cases = [evaluate(x,devices[str(x["args"][4])]) for x in rows]
    totals = {c:{m:s.counts([x for x in cases if x["args"][-1]==c],m) for m in MODES} for c in s.SCENES}
    interval = None
    if split=="holdout":
        delta = []
        for k in SEEDS[split]:
            group = [x for x in cases if x["args"][4]==k and x["args"][-1]!="clear"]
            delta.append(s.counts(group,"calibrated")["light"]-s.counts(group,"correct")["light"])
        draws = np.random.default_rng(985).integers(12,size=(10000,12))
        interval = np.quantile(np.asarray(delta)[draws].sum(1),[.025,.975]).tolist()
    return dict(cases=cases,devices=devices,totals=totals,passed=gate(devices,totals),interval=interval,
                touching=sum(x["touching"]>0 for x in cases))


def smoke(root):
    root.mkdir(exist_ok=True,parents=True)
    probe = scan()
    device = hardware(probe,9859000)
    if not valid_device(device):
        raise ValueError("invalid probe")
    row = s.simulate(("dev","box",33,43,9859000,135,"near"))
    with (root/"probe.xz").open("xb") as f:
        f.write(lzma.compress(json.dumps(probe,allow_nan=False).encode()))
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
    result = analyze(rows,split,json.loads(lzma.decompress((root/"probe.xz").read_bytes())))
    if opt.action=="verify":
        if result!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        r.write_json(out/"summary.json",result)
    print(split,result["passed"],result["touching"],result["interval"])


if __name__=="__main__":
    main()
