"""Recover pressure grid rotation and translation as a set of feasible poses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import segmented_scale as s, square_calibration as sq

v,r = s.v,s.r
ROOT = Path("experiments/grid_rotation")
SEEDS = {"dev":range(9861000,9861004),"holdout":range(9860100,9860112)}
ITEMS = {"dev":(("box",32,41),("box",46,53),("cylinder",41,48)),
         "holdout":(("box",34,42),("box",42,51),("box",50,57),
                    ("cylinder",39,48),("cylinder",48,55))}
MODES = ("whole","correct","translation","calibrated","jump","missing")
PITCH = 6.5


def jobs(split):
    return [(split,t,w,h,k,m,c) for k in SEEDS[split] for t,w,h in ITEMS[split]
            for m in (135,155) for c in s.SCENES]


def positions():
    for x in (-26,-14,-2,11,25):
        for y in (-26,-14,-2,11,25):
            yield np.array([x,y])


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



def rotation(angle):
    t = np.deg2rad(angle)
    return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])


def slack(points):
    return 2*np.sin(np.deg2rad(.125))*np.linalg.norm(points,axis=1)[:,None]


def locate(samples):
    if len(samples)!=25 or any(f is None or not 80<=f<=120 for _,_,f in samples):
        return None
    xy,ids = np.array([x for x,_,_ in samples]),np.array([i for _,i,_ in samples])
    if (xy.shape!=(25,2) or ids.shape!=(25,2) or not np.isfinite([xy,ids]).all()
            or (ids<0).any() or (ids>=16).any() or (ids!=np.floor(ids)).any()):
        return None
    error = 1.+slack(xy)
    fits = []
    for angle in np.arange(-30.,30.1,.5):
        base = xy@rotation(angle)+52-ids*PITCH
        lo = np.max(base-PITCH-error,axis=0)
        hi = np.min(base+error,axis=0)
        if (hi>=lo).all():
            fits.append([float(angle),lo.tolist(),hi.tolist()])
    return fits or None


def exact(origin,angle):
    point = (np.asarray(origin)@rotation(angle)).tolist()
    return [[angle,point,point]]


def contains(fits,origin,true_angle):
    q = origin@rotation(true_angle)
    return bool(fits and any(abs(a-true_angle)<=.25 and (q>=lo).all() and (q<=hi).all()
                             for a,lo,hi in fits))


def hardware(probe,k):
    rng = np.random.default_rng([9860,k])
    origin = rng.uniform(-5,5,2)
    angle = float(rng.uniform(10,24)*rng.choice([-1,1]))
    samples,errors = [],[]
    for row in probe:
        xy = sq.center(s.w.codec.decode(row["frame"]))+rng.uniform(-.25,.25,2)
        points = np.asarray([p for t in row["contacts"] for p in t])
        raw = (points[:,:2]-v.CAM[:2])*1000
        errors.append(float(np.max(np.linalg.norm(raw-xy,axis=1))))
        ids = np.floor(((raw-origin)@rotation(angle)+52)/PITCH).astype(int)
        if ids.min()<0 or ids.max()>15:
            raise ValueError("probe off grid")
        load = np.zeros((16,16))
        np.add.at(load,tuple(ids.T),points[:,2]/len(row["contacts"]))
        cell = np.unravel_index(load.argmax(),load.shape)
        samples.append([xy.tolist(),[int(i) for i in cell],float(load[cell]+rng.normal(0,2))])
    x,c,f = samples[0]
    results = {"calibrated":locate(samples),
               "jump":locate([(x,[c[0]+2,c[1]],f)]+samples[1:]),
               "missing":locate([(x,c,None)]+samples[1:])}
    return dict(origin=origin.tolist(),angle=angle,max_error=max(errors),samples=samples,results=results)


def select_region(bounds,fits,ideal=False):
    if not fits or bounds is None:
        return None
    points = np.array([[x,y] for x in bounds[:,0] for y in bounds[:,1]])
    if not np.isfinite(points).all():
        return None
    margin = 3 if ideal else 3+slack(points)
    edges = np.linspace(-52,52,17)
    cells = np.zeros((16,16),bool)
    for angle,lo,hi in fits:
        p = points@rotation(angle)
        low = (p-margin).min(0)-hi
        high = (p+margin).max(0)-lo
        if np.any(low< -52) or np.any(high>52):
            return None
        keep = (edges[1:,None]>=low)&(edges[:-1,None]<=high)
        cells |= np.outer(keep[:,0],keep[:,1])
    return cells


def evaluate(row,device):
    bounds = s.component(s.w.codec.decode(row["depth"]))
    origin,angle = device["origin"],device["angle"]
    rot = rotation(angle)
    steps = []
    for step in row["contacts"]:
        points = np.array(step).reshape(-1,4)
        points[:,:2] = ((points[:,:2]-v.CAM[:2])*1000-origin)@rot/1000+v.CAM[:2]
        steps.append(points.tolist())
    loads,target,full = s.packets(steps,16)
    oracle = select_region(bounds,exact(origin,angle),True)
    record = dict(args=row["args"],touching=row["touching"])
    for m in MODES:
        if m=="whole":
            mask = np.ones((16,16),bool)
        elif m=="correct":
            mask = oracle
        elif m=="translation":
            mask = select_region(bounds,exact(origin,0),True)
        else:
            mask = select_region(bounds,device["results"][m])
        if m=="calibrated":
            record["omitted"] = mask is not None and (oracle is None or bool((oracle&~mask).any()))
        z = record[m] = dict(light=s.select(mask,loads,row["args"]),extra=None,lost=None,cells=0)
        if mask is not None:
            z.update(extra=float(np.mean((loads-target)[20:70,mask].sum(1))),
                     lost=float(np.mean(full[20:70]-target[20:70,mask].sum(1))),cells=int(mask.sum()))
    return record

def valid_device(device):
    z = device["results"]
    if z["jump"] is not None or z["missing"] is not None or z["calibrated"] is None:
        return False
    return device["max_error"]<=1 and contains(z["calibrated"],device["origin"],device["angle"])


def gate(devices,totals):
    if not all(valid_device(x) for x in devices.values()):
        return False
    for t in totals.values():
        if any(t[m]["heavy_as_light"] or t[m]["leaked"] for m in ("correct","calibrated")):
            return False
    def cover(m):
        return sum(totals[k][m]["light"] for k in s.SCENES[1:])
    return cover("calibrated")>=.7*cover("correct") and cover("calibrated")>cover("whole")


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
        draws = np.random.default_rng(986).integers(12,size=(10000,12))
        interval = np.quantile(np.asarray(delta)[draws].sum(1),[.025,.975]).tolist()
    return dict(cases=cases,devices=devices,totals=totals,passed=gate(devices,totals) and not any(x["omitted"] for x in cases),interval=interval,
                touching=sum(x["touching"]>0 for x in cases))


def smoke(root):
    root.mkdir(exist_ok=True,parents=True)
    probe = scan()
    device = hardware(probe,9869000)
    if not valid_device(device):
        raise ValueError("invalid probe")
    row = s.simulate(("dev","box",32,41,9869000,135,"near"))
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
