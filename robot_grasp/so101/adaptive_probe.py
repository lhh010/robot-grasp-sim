"""Replay budgeted adaptive queries of a monotone pressure boundary."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import edge_calibration as e

b = e.b

ROOT = Path("experiments/adaptive_probe")
SEEDS = {"dev":range(9331000,9331004), "holdout":range(9330100,9330112)}
OBJECTS = {"dev":(("box",36,44), ("box",48,56), ("cylinder",44,52)),
           "holdout":(("box",33,42), ("box",43,51), ("box",52,59),
                      ("cylinder",40,49), ("cylinder",49,57))}
MODES = ("old","coarse","single","single_fault","vote","vote_fault")
v = b.v


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in b.j.old.MASSES for mu in b.j.old.SURFACES[split]]


def scan():
    m = mj.MjModel.from_xml_string(f"""<mujoco><visual><global offwidth="320" offheight="320"/></visual>
    <worldbody><geom name="desk" type="box" pos=".39 -.12 -.035" size=".49 .43 .035"/>
    <camera name="overhead" pos="{v.CAM[0]} {v.CAM[1]} {v.CAM[2]}" fovy="{v.FOV}"/>
    <body><freejoint/><geom type="sphere" size=".01" mass=".1"/></body></worldbody></mujoco>""")
    d = mj.MjData(m)
    rows = []
    with mj.Renderer(m,height=v.PIXELS,width=v.PIXELS) as rr:
        rr.enable_depth_rendering()
        for offset in range(-16,65):
            mj.mj_resetData(m,d)
            d.qpos[:3] = (v.CAM[0]+offset/1000,v.CAM[1],.011)
            mj.mj_step(m,d,nstep=250)
            loads=[]
            for _ in range(50):
                mj.mj_step(m,d)
                loads.append(b.integrate(m,d,m.geom("desk").id))
            rr.update_scene(d,camera="overhead")
            depth=rr.render().astype("<f4",copy=True)
            rows.append(dict(center=e.center(depth),loads=np.mean(loads,axis=0).tolist(),
                             frame=b.j.d.c.t.f.a.encode(depth)))
    return rows



def search(read,repeat):
    def query(i):
        votes = []
        for _ in range(3 if repeat else 1):
            x,y = read(i)
            if not np.isfinite([x,y]).all():
                return None,None
            if y>80 or y<20:
                votes.append(bool(y>80))
                if votes.count(votes[-1]) >= (2 if repeat else 1):
                    return x,votes[-1]
        return None,None

    lo,hi = 0,80
    left,on = query(lo)
    right,off = query(hi)
    if on is not True or off is not False:
        return None
    while hi-lo>1:
        mid = (lo+hi)//2
        x,state = query(mid)
        if state is None:
            return None
        if state:
            lo,left = mid,x
        else:
            hi,right = mid,x
    return float(left-.5) if 0<right-left<=3 else None


def calibrations(probe,seed):
    rng = np.random.default_rng([9330,seed])
    x = np.array([r["center"] for r in probe])+rng.uniform(-.5,.5,81)
    loads = np.array([r["loads"] for r in probe])[:,:,None]+rng.normal(0,2,(81,3,3))
    blocks = []
    for j in range(3):
        def run(mode):
            trace = []
            def read(i):
                k = sum(t[0]==i for t in trace)
                y = float(loads[i,j,k])
                if mode.endswith("fault") and i==40 and k==0:
                    y = 100-y
                trace.append((i,float(x[i]),y))
                return x[i],y
            estimate = search(read,mode.startswith("vote"))
            return dict(edge=estimate,reads=[list(t) for t in trace])
        data = {mode:run(mode) for mode in MODES[2:]}
        data["coarse"] = dict(edge=e.locate(x[::4],loads[::4,j,0]),
                              reads=[[i,float(x[i]),float(loads[i,j,0])] for i in range(0,81,4)])
        blocks.append(data)
    for data in blocks:
        data["old"] = dict(edge=blocks[-1]["coarse"]["edge"],reads=[])
    return blocks


def evaluate(row,model,blocks):
    refs = b.evaluate(row,model)
    result = dict(args=row["args"])
    for i,edge in enumerate(b.EDGES):
        r = refs[str(edge)]
        agreement = r["shared_drift"]["confirmed"]
        choices = {m:e.decide(row.get("edge_mm"),blocks[i][m]["edge"],agreement) for m in MODES}
        result[str(edge)] = dict(lost_g=r["lost_g"],**choices)
    return result


def summarize(cases,edge):
    pairs = [(x["args"][-2],x[str(edge)]) for x in cases]
    z = {m:b.t.counts([(mass,r[m]) for mass,r in pairs]) for m in MODES}
    lost = [r for _,r in pairs if r["lost_g"] is not None and r["lost_g"]>5.]
    for m in MODES:
        z[m]["leaked"] = sum(r[m] is True for r in lost)
    return z


def gate(cases,physics,totals,estimates):
    if physics["strict"]!=len(cases):
        return False
    for blocks in estimates.values():
        for data in blocks:
            for m in ("vote","vote_fault"):
                if data[m]["edge"] is None or len(data[m]["reads"])>19:
                    return False
    for edge in b.EDGES:
        z = totals[str(edge)]
        if any(x[str(edge)]["vote"]!=x[str(edge)]["vote_fault"] for x in cases):
            return False
        a = z["vote"]
        if a["heavy_as_light"] or a["leaked"] or a["light"]<z["coarse"]["light"]+(edge==28):
            return False
        if edge==55 and a["light"]<len(cases)/4:
            return False
    return True


def analyze(rows,split,probe):
    if [tuple(r["args"]) for r in rows]!=jobs(split):
        raise ValueError("cohort drift")
    for a,r in zip(rows[::2],rows[1::2],strict=True):
        if any(a.get(k)!=r.get(k) for k in ("frames","edge_mm","candidate","gate","path_hash")):
            raise ValueError("surface plan drift")
    if len(probe)!=81 or any(e.center(b.j.d.c.t.f.a.decode(x["frame"]))!=x["center"] for x in probe):
        raise ValueError("probe depth mismatch")
    estimates = {str(k):calibrations(probe,k) for k in SEEDS[split]}
    model = b.g.model()
    cases = [evaluate(x,model,estimates[str(x["args"][4])]) for x in rows]
    physics = {k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
               for k in ("success","strict","alarm","collision","high","released")}
    totals = {str(e):summarize(cases,e) for e in b.EDGES}
    if split=="holdout":
        draws = np.random.default_rng(933).integers(12,size=(10000,12))
        for edge in b.EDGES:
            blocks = [summarize([x for x in cases if x["args"][4]==k],edge) for k in SEEDS[split]]
            delta = np.array([z["vote"]["light"]-z["coarse"]["light"] for z in blocks])
            totals[str(edge)]["interval"] = np.quantile(delta[draws].sum(1),[.025,.975]).tolist()
    return dict(cases=cases,physics=physics,estimates=estimates,totals=totals,
                passed=gate(cases,physics,totals,estimates))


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
        row = b.simulate(("dev","box",36,44,9339000,135,1.), True)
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
