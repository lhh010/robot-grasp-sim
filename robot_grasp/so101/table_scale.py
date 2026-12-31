"""Independent simulated scale under the work surface, read before approach ends."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import load_fusion as f, load_discriminant as d

j = f.j
ROOT = Path("experiments/table_scale")
SEEDS = {"dev":range(9291000,9291004), "holdout":range(9290100,9290112)}
OBJECTS = {"dev":(("box",36,44),("box",48,54),("cylinder",45,52)),
           "holdout":(("box",33,40),("box",44,51),("box",53,59),("cylinder",41,48),("cylinder",50,57))}
STREAMS = ("nominal","stress","drift","missing","bad_cal","partial","extra")


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in j.old.MASSES for mu in j.old.SURFACES[split]]


def support(model,data,desk):
    gravity = model.opt.gravity
    force = np.empty(6)
    total = 0.
    for i,c in enumerate(data.contact):
        if c.efc_address < 0 or desk not in c.geom:
            continue
        mj.mj_contactForce(model,data,i,force)
        world = c.frame.reshape(3,3).T @ force[:3]
        total += (1 if c.geom[0]==desk else -1)*float(world @ -gravity)
    return total*1000/float(gravity@gravity)


def standard():
    model = mj.MjModel.from_xml_string("""<mujoco><worldbody>
        <geom name="table" type="plane" size="1 1 .1"/>
        <body pos="0 0 .03"><freejoint/><geom type="box" size=".02 .02 .02" mass=".1"/></body>
        </worldbody></mujoco>""")
    data = mj.MjData(model)
    mj.mj_step(model,data,nstep=500)
    value = support(model,data,model.geom("table").id)
    if abs(value-100.)>.1:
        raise ValueError("force conversion")
    return value


class Observer(f.Observer):
    def measure_grip(self,obs,paths,mode):
        self.table_trace = []
        run = super().measure_grip(obs,paths,mode)
        run["scale"] = self.table_trace
        return run

    def contact_sample(self,phase):
        result = super().contact_sample(phase)
        if phase=="approach":
            self.table_trace.append(support(self.m,self.d,self.desk))
        return result


class Mu110(Observer):
    surface = 1.10


class Mu120(Observer):
    surface = 1.20


def simulate(args, parity=False):
    row = j.a.simulate(args[:6], {1.:Observer, 1.1:Mu110, 1.2:Mu120}[args[-1]], ("drive95",))
    result = dict(args=args, status=row["decision"]["status"], candidate=row["decision"]["candidate"],
                  frames=[j.d.c.t.f.a.sha(j.d.c.t.f.a.decode(x)) for x in row["frames"]])
    if not row["results"]:
        return result
    arm = row["results"]["drive95"]
    result.update(gate=arm["status"], path_hash=arm.get("path_hash"))
    if arm["status"] != "admitted":
        return result
    r = j.a.run_of(row, "drive95")
    j.d.verify(r, r, "drive95")
    scale = r.pop("scale")
    if len(scale)!=r["intervention"]["planned"]["approach"]:
        raise ValueError("approach clock")
    result["scale"] = np.mean(np.reshape(scale,(-1,10)),axis=1).tolist()
    result['vertical'] = r.pop('vertical')
    trace = r.pop("joints")
    info = r["intervention"]
    plan = info["planned"]
    if [(x[0], x[1]) for x in trace] != [(x[0], x[1]) for x in r["telemetry"]["trace"] if x[0]<=plan["lift"]]:
        raise ValueError("sample grid")
    for name, mu in (("box_finger", args[-1]), ("box_desk", 1.6)):
        if r["contacts"].get(name, 0) and r["mixed"].get(name) != mu:
            raise ValueError("surface mismatch")
    result.update(trace=trace, plan=plan, trajectory=r["trajectory"], outcome=j.a.outcome(r),
                  abort=(info["abort"] or {}).get("step"), mixed=r["mixed"], drive100=r["drive100"],
                  early_open=plan["close"]+r["first"]["step"] if r["first"] else None)
    if parity:
        base = j.a.simulate(args[:6], j.d.Trial, ("drive95",))
        if r != j.a.run_of(base, "drive95"):
            raise ValueError("observer changed execution")
        result["parity"] = True
    return result


def device(seed):
    rng = np.random.default_rng([9290,seed])
    gain, zero = rng.uniform(.94,1.06), rng.uniform(-12.,12.)
    calib = [float(np.median(zero+gain*x+rng.normal(0,2,100))) for x in (0,200,100)]
    return gain, zero, calib


def sample(row,stream):
    _,shape,w,h,seed,_,_ = row["args"]
    gain,zero,calib = device(seed)
    rng = np.random.default_rng([9291,seed,w,h,int(shape=="box")])
    n = len(row["scale"])
    keep = rng.random(n)>=.25
    for i in range(n):
        if rng.random()<.04:
            keep[i:i+int(rng.integers(3,7))] = False
    if stream=="nominal":
        keep[:] = True
    if stream=="missing":
        keep[:] = False
    if stream=="bad_cal":
        calib[2] += 10.
    noise = rng.normal(0,2 if stream=="nominal" else 6,n)
    packets = []
    for i,m in enumerate(row["scale"]):
        if not keep[i]:
            continue
        step = (i+1)*10
        bias = {"drift":-.006*step,"partial":-20.,"extra":20.}.get(stream,0.)
        packets.append((step,step+21,zero+gain*(m+bias)+noise[i]))
    return packets,calib


def decide(packets,calib,deadline):
    x = [v for step,arrival,v in packets if 200<step<=700 and arrival<=deadline]
    result = dict(n=len(x),raw=None,estimate=None,light=None)
    if len(x)<20:
        return dict(result,reason="missing")
    raw = result["raw"] = float(np.median(x))
    low,high,check = calib
    gain = (high-low)/200.
    if (not np.isfinite(calib).all() or not .90<=gain<=1.10 or abs((check-low)/gain-100)>2):
        return dict(result,reason="calibration")
    if not np.isfinite(x).all() or np.ptp(np.quantile(x,[.25,.75]))>12*gain:
        return dict(result,reason="unstable")
    estimate = (raw-low)/gain
    result.update(estimate=estimate, light=bool(estimate+4<145),reason="valid")
    return result


def evaluate(row,model):
    result = dict(args=row["args"])
    admitted = row.get("gate")=="admitted"
    for s in STREAMS:
        result[s] = decide(*sample(row,s),row["plan"]["approach"]) if admitted else dict(
            light=None,raw=None,estimate=None,reason="reject",n=0)
    for s in ("nominal","stress","drift"):
        result["lda_"+s] = d.decide(model,f.evaluate(row,s)["240"])["learned"]
    return result


def counts(pairs):
    return dict(light=sum(m==135 and v is True for m,v in pairs),
                heavy_as_light=sum(m==155 and v is True for m,v in pairs),
                missing=sum(v is None for m,v in pairs))


def stats(cases,s):
    obs = [(x["args"][-2],x[s]) for x in cases]
    z = counts([(m,v["light"]) for m,v in obs])
    z["raw"] = counts([(m,None if v["raw"] is None else v["raw"]+4<145) for m,v in obs])
    errors = [abs(m-v["estimate"]) for m,v in obs if v["estimate"] is not None]
    z["median_error"] = float(np.median(errors)) if errors else None
    return z


def gate(n,physics,totals):
    if physics["strict"]!=n:
        return False
    for s in ("nominal","stress","drift"):
        z = totals[s]
        if z["heavy_as_light"] or z["light"]<n/4 or z["median_error"] is None or z["median_error"]>10:
            return False
    return all(totals[s]["missing"]==n for s in ("bad_cal","missing"))


def analyze(rows,split):
    if [tuple(x["args"]) for x in rows]!=jobs(split):
        raise ValueError("cohort")
    for left,right in zip(rows[::2],rows[1::2],strict=True):
        if any(left.get(k)!=right.get(k) for k in ("status","frames","candidate","gate","path_hash")):
            raise ValueError("unpaired plan")
    model = json.loads((d.ROOT/"model.json").read_bytes())
    cases = [evaluate(r,model) for r in rows]
    totals = {s:stats(cases,s) for s in STREAMS}
    physics = {k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
               for k in ("success","strict","alarm","collision","high","released")}
    indices = np.random.default_rng(929).integers(12,size=(10000,12))
    for s in ("nominal","stress","drift"):
        totals[s]["lda"] = counts([(x["args"][-2],x["lda_"+s]) for x in cases])
        if split=="holdout":
            blocks = np.array([stats([x for x in cases if x["args"][4]==k],s)["light"] for k in SEEDS[split]])
            totals[s]["interval"] = np.quantile(blocks[indices].sum(axis=1),[.025,.975]).tolist()
    return dict(cases=cases,totals=totals,physics=physics,passed=gate(len(rows),physics,totals),
                calibration={str(k):device(k)[2] for k in SEEDS[split]})
def collect(task):
    path, args = task
    records = [simulate(x) for x in args]
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(j.d.c.t.d.c.canonical(records),preset=3))
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke","collect","verify"))
    parser.add_argument("--split", choices=tuple(SEEDS), default="dev")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=4)
    opt = parser.parse_args()
    root, split = opt.root, opt.split
    if opt.action == "smoke":
        row = simulate(("dev","box",36,44,9299000,135,1.), True)
        root.mkdir(parents=True, exist_ok=True)
        j.old.dump(root/"smoke.json", {k:row[k] for k in ("args","parity","trajectory","outcome")})
        print("control parity", row["parity"], "standard", standard())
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
            list(pool.map(collect,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    summary = analyze(rows, split)
    if opt.action == "verify":
        if summary != json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        j.old.dump(out/"summary.json", summary)
    print(summary["physics"], "passed", summary["passed"])


if __name__ == "__main__":
    main()
