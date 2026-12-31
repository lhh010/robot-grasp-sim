"""Independent four-edge calibration for the archived square-region experiment."""
import argparse
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import scale_region as r, edge_calibration as e

v = r.vision
codec = r.edge_independent
ROOT = Path("experiments/square_calibration")
FACES = ((0,1),(0,-1),(1,1),(1,-1))
SIGNS = ((1,1),(1,-1),(-1,1),(-1,-1))
MODES = ("aligned","offset","calibrated","failed")


def center(image):
    if image.shape!=(v.PIXELS,v.PIXELS) or not np.isfinite(image).all() or image.min()<=0:
        raise ValueError("invalid image")
    y,x = np.nonzero(v.CAM[2]-image>.005)
    if len(x)<50 or min(x.min(),y.min())<2 or max(x.max(),y.max())>=len(image)-2:
        raise ValueError("probe not visible")
    xy = v.world_xy(x-v.ROI,y-v.ROI,image[y,x].astype(float))
    return 500*(xy.max(0)+xy.min(0)-2*np.array(v.CAM[:2]))


def positions():
    for axis,sign in FACES:
        for distance in range(17,56,2):
            yield sign*distance*np.eye(2)[axis]
    for distance in (32,40):
        for signs in SIGNS:
            yield distance*np.array(signs)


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
            rows.append(dict(contacts=loads,frame=codec.encode(depth)))
    return rows


def measurements(probe,seed):
    if len(probe)!=88:
        raise ValueError("incomplete scan")
    rng = np.random.default_rng([936,seed])
    xy = np.array([center(codec.decode(x["frame"])) for x in probe])
    weights = np.array([np.mean(r.sensor.region_trace(x["contacts"])[0]) for x in probe])
    return xy+rng.uniform(-.5,.5,xy.shape),weights+rng.normal(0,2,len(probe))


def inside(points,limits,margin=0):
    return (limits is not None and np.isfinite(points).all() and
            all(np.max(sign*points[:,axis])+margin<=limit
                for (axis,sign),limit in zip(FACES,limits,strict=True)))


def calibrate(xy,weights,offset):
    if xy.shape!=(88,2) or weights.shape!=(88,):
        return None
    limits = []
    for i,(axis,sign) in enumerate(FACES):
        nominal = 36+sign*offset[axis]
        ids = [20*i+k for k,u in enumerate(range(17,56,2)) if abs(u-nominal)<=11]
        if len(ids)!=12:
            return None
        edge = e.locate(sign*xy[ids,axis],weights[ids])
        if edge is None:
            return None
        limits.append(edge)
    for pt,y in zip(xy[80:],weights[80:],strict=True):
        valid = y>80 if inside(pt[None,:],limits) else y<20
        if not valid or not np.isfinite(y) or not np.isfinite(pt).all():
            return None
    return limits


def device(probe,seed):
    xy,w = measurements(probe,seed)
    values = [calibrate(xy,w,d) for d in r.OFFSETS[8]]
    w[80] = 0.
    failed = [calibrate(xy,w,d) for d in r.OFFSETS[8]]
    if any(z is not None for z in failed):
        raise ValueError("missed corner fault")
    return dict(calibrated=values,failed=failed)


def evaluate(row,device):
    case = r.evaluate(row)["stress"]
    box = r.bounds(codec.decode(row["depth"]))
    result = dict(args=row["args"],aligned=case["guard_0"],offset=case["guard_8"])
    for name,limits in device.items():
        result[name] = [case["local"]["light"] if box is not None and edge is not None
                        and inside((box-v.CAM[:2])*1000,edge,3) else None for edge in limits]
    return result

def counts(cases,m):
    return dict(light=sum(x["args"][-2]==135 and r.envelope(x[m],135) for x in cases),
                heavy=sum(x["args"][-2]==155 and r.envelope(x[m],155) for x in cases),
                missing=sum(None in x[m] for x in cases),
                inactive=sum(all(v is None for v in x[m]) for x in cases))


def analyze(probe,split):
    source = r.ROOT/split
    rows = [x for p in sorted(source.glob("[0-9]*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    summary,cases = r.analyze(rows,split)
    if summary!=json.loads((source/"summary.json").read_bytes()) or not summary["passed"]:
        raise ValueError("historical replay drift")
    devices = {str(k):device(probe,k) for k in r.SEEDS[split]}
    cases = [evaluate(x,devices[str(x["args"][4])]) for x in rows]
    z = {m:counts(cases,m) for m in MODES}
    if split=="holdout":
        delta = []
        for k in r.SEEDS[split]:
            group = [x for x in cases if x["args"][4]==k]
            delta.append(counts(group,"calibrated")["light"]-counts(group,"offset")["light"])
        draws = np.random.default_rng(936).integers(12,size=(10000,12))
        z["interval"] = np.quantile(np.asarray(delta)[draws].sum(1),[.025,.975]).tolist()
    a = z["calibrated"]
    passed = (not a["heavy"] and a["light"]>z["offset"]["light"] and a["light"]>=len(rows)/8
              and z["failed"]["inactive"]==len(rows))
    return dict(cases=cases,devices=devices,totals=z,passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("scan","collect","verify"))
    parser.add_argument("--split",choices=tuple(r.SEEDS),default="dev")
    parser.add_argument("--root",type=Path,default=ROOT)
    opt = parser.parse_args()
    root,split = opt.root,opt.split
    path = root/"probe.xz"
    if opt.action=="scan":
        root.mkdir(parents=True,exist_ok=True)
        data = lzma.compress(json.dumps(scan(),allow_nan=False).encode())
        with path.open("xb") as f:
            f.write(data)
        return
    if split=="holdout" and not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate")
    result = analyze(json.loads(lzma.decompress(path.read_bytes())),split)
    out = root/split/"summary.json"
    if opt.action=="verify":
        if result!=json.loads(out.read_bytes()):
            raise ValueError("replay drift")
    else:
        out.parent.mkdir(exist_ok=False)
        r.write_json(out,result)
    print(result["passed"],result["totals"])


if __name__=="__main__":
    main()
