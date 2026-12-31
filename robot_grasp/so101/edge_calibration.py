"""Locate virtual scale edges from a separate depth-visible contact probe."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import scale_boundary as b

ROOT = Path("experiments/edge_calibration")
SEEDS = {"dev":range(9321000,9321004), "holdout":range(9320100,9320112)}
OBJECTS = {"dev":(("box",36,45), ("box",49,56), ("cylinder",44,51)),
           "holdout":(("box",33,41), ("box",43,52), ("box",52,60),
                      ("cylinder",40,48), ("cylinder",49,58))}
MODES = ("correct","stale","calibrated","failed")
v = b.v


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in b.j.old.MASSES for mu in b.j.old.SURFACES[split]]


def center(image):
    roi = image
    y,x = np.nonzero(v.CAM[2]-roi>.005)
    if (image.shape!=(v.PIXELS,v.PIXELS) or not np.isfinite(roi).all() or np.any(roi<=0) or len(x)<50 or min(x.min(),y.min())<2 or
            max(x.max(),y.max())>=len(roi)-2):
        raise ValueError("probe not visible")
    xyz = v.world_xy(x-v.ROI,y-v.ROI,roi[y,x].astype(float))
    return float(500*(xyz[:,0].min()+xyz[:,0].max()-2*v.CAM[0]))


def scan():
    m = mj.MjModel.from_xml_string(f"""<mujoco><visual><global offwidth="320" offheight="320"/></visual>
    <worldbody><geom name="desk" type="box" pos=".39 -.12 -.035" size=".49 .43 .035"/>
    <camera name="overhead" pos="{v.CAM[0]} {v.CAM[1]} {v.CAM[2]}" fovy="{v.FOV}"/>
    <body><freejoint/><geom type="sphere" size=".01" mass=".1"/></body></worldbody></mujoco>""")
    d = mj.MjData(m)
    rows = []
    with mj.Renderer(m,height=v.PIXELS,width=v.PIXELS) as rr:
        rr.enable_depth_rendering()
        for offset in range(-16,65,4):
            mj.mj_resetData(m,d)
            d.qpos[:3] = (v.CAM[0]+offset/1000,v.CAM[1],.011)
            mj.mj_step(m,d,nstep=250)
            loads=[]
            for _ in range(50):
                mj.mj_step(m,d)
                loads.append(b.integrate(m,d,m.geom("desk").id))
            rr.update_scene(d,camera="overhead")
            depth=rr.render().astype("<f4",copy=True)
            rows.append(dict(center=center(depth),loads=np.mean(loads,axis=0).tolist(),
                             frame=b.j.d.c.t.f.a.encode(depth)))
    return rows


def locate(centers,loads):
    x,y = np.asarray(centers),np.asarray(loads)
    if x.shape!=y.shape or x.ndim!=1 or not np.isfinite([x,y]).all() or np.any(np.diff(x)<=0):
        return None
    on = y>80
    k = int(on.sum())
    if not 0<k<len(x) or not on[:k].all() or not (y[k:]<20).all() or x[k]-x[k-1]>6:
        return None
    return float(x[k-1]-.5)


def calibrate(rows,seed):
    rng = np.random.default_rng([9320,seed])
    x = np.array([r["center"] for r in rows])+rng.uniform(-.5,.5,len(rows))
    loads = np.array([r["loads"] for r in rows])+rng.normal(0,2,(len(rows),len(b.EDGES)))
    edges = [locate(x,y) for y in loads.T]
    loads[len(x)//2,:]=50.
    if any(locate(x,y) is not None for y in loads.T):
        raise ValueError("ambiguous calibration accepted")
    return edges

def decide(right,edge,agreement):
    if edge is None or not np.isfinite(edge) or right is None or not np.isfinite(right):
        return None
    return agreement if right+3<=edge else None


def evaluate(row,model,edges):
    refs = b.evaluate(row,model)
    result = dict(args=row["args"])
    for i,e in enumerate(b.EDGES):
        r = refs[str(e)]
        joint = r["shared_drift"]
        right = row.get("edge_mm")
        result[str(e)] = dict(lost_g=r["lost_g"],correct=joint["primary"],
                              stale=r["misaligned"]["primary"],
                              calibrated=decide(right,edges[i],joint["confirmed"]),
                              failed=decide(right,None,joint["confirmed"]))
    return result


def summarize(cases,edge):
    pairs = [(x["args"][-2],x[str(edge)]) for x in cases]
    z = {m:b.t.counts([(mass,r[m]) for mass,r in pairs]) for m in MODES}
    lost = [r for _,r in pairs if r["lost_g"] is not None and r["lost_g"]>5.]
    z.update(lost=len(lost), leaked=sum(r["calibrated"] is True for r in lost),
             stale_leaked=sum(r["stale"] is True for r in lost))
    return z


def gate(n,physics,totals):
    if physics["strict"]!=n:
        return False
    for edge in b.EDGES:
        z = totals[str(edge)]
        if z["leaked"] or z["calibrated"]["heavy_as_light"] or z["failed"]["missing"]!=n:
            return False
        if z["calibrated"]["light"] < {12:0,28:1,55:n/4}[edge]:
            return False
    return True


def analyze(rows,split,probe):
    if [tuple(r["args"]) for r in rows]!=jobs(split):
        raise ValueError("cohort drift")
    for a,r in zip(rows[::2],rows[1::2],strict=True):
        if any(a.get(k)!=r.get(k) for k in ("frames","edge_mm","candidate","gate","path_hash")):
            raise ValueError("surface plan drift")
    if len(probe)!=21 or any(center(b.j.d.c.t.f.a.decode(x["frame"]))!=x["center"] for x in probe):
        raise ValueError("probe depth mismatch")
    estimates = {str(k):calibrate(probe,k) for k in SEEDS[split]}
    model = b.g.model()
    cases = [evaluate(x,model,estimates[str(x["args"][4])]) for x in rows]
    physics = {k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
               for k in ("success","strict","alarm","collision","high","released")}
    totals = {str(e):summarize(cases,e) for e in b.EDGES}
    if split=="holdout":
        draws = np.random.default_rng(932).integers(12,size=(10000,12))
        for edge in b.EDGES:
            blocks = [summarize([x for x in cases if x["args"][4]==k],edge) for k in SEEDS[split]]
            delta = np.array([z["calibrated"]["light"]-z["correct"]["light"] for z in blocks])
            totals[str(edge)]["interval"] = np.quantile(delta[draws].sum(1),[.025,.975]).tolist()
    return dict(cases=cases,physics=physics,estimates=estimates,totals=totals,
                passed=gate(len(rows),physics,totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke","collect","verify"))
    parser.add_argument("--split", choices=tuple(SEEDS), default="dev")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    opt = parser.parse_args()
    root, split = opt.root, opt.split
    if opt.action == "smoke":
        probe = scan()
        root.mkdir(parents=True, exist_ok=True)
        with (root/"probe.xz").open("xb") as fd:
            fd.write(lzma.compress(json.dumps(probe,allow_nan=False).encode()))
        row = b.simulate(("dev","box",36,45,9329000,135,1.), True)
        root.mkdir(parents=True, exist_ok=True)
        b.j.old.dump(root/"smoke.json", {k:row[k] for k in ("args","parity","trajectory","outcome")})
        print("control parity", row["parity"], "standard", b.t.standard())
        return
    if split == "holdout" and not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    out = root/split
    if opt.action == "collect":
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("use a new output folder")
        cohort = jobs(split)
        tasks = [(out/f"{i:03}.xz",cohort[i:i+2]) for i in range(0,len(cohort),2)]
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(b.collect,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    probe = json.loads(lzma.decompress((root/"probe.xz").read_bytes()))
    summary = analyze(rows, split, probe)
    if opt.action == "verify":
        if summary != json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        b.j.old.dump(out/"summary.json", summary)
    print(summary["physics"], "passed", summary["passed"])


if __name__ == "__main__":
    main()
