"""Simulated pressure-sensitive region with a depth-only boundary check."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import load_confirmation as c
from robot_grasp.vision import novel_depth_proposals as v

t, g = c.t, c.g
j = t.j
ROOT = Path("experiments/scale_boundary")
SEEDS = {"dev":range(9311000,9311004), "holdout":range(9310100,9310112)}
OBJECTS = {"dev":(("box",35,43), ("box",48,55), ("cylinder",45,53)),
           "holdout":(("box",34,43), ("box",44,52), ("box",53,61),
                      ("cylinder",41,49), ("cylinder",50,58))}
EDGES = (12,28,55)
CHANNELS = ("stress","shared_drift","misaligned")
MODES = ("table","confirmed","visual","primary")


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in j.old.MASSES for mu in j.old.SURFACES[split]]


def rightmost(depth):
    roi = depth[v.ROI:-v.ROI,v.ROI:-v.ROI]
    if depth.shape != (v.PIXELS,v.PIXELS) or not np.isfinite(roi).all() or np.any(roi<=0):
        return None
    z = v.CAM[2]-roi
    y,x = np.nonzero(z>.005)
    if (len(y)<150 or np.any(z[y,x]>=.100) or min(x.min(),y.min())<2 or max(x.max(),y.max())>=len(roi)-2):
        return None
    points = v.world_xy(x,y,roi[y,x].astype(float))
    return float((points[:,0].max()-v.CAM[0])*1000)


def integrate(model,data,desk):
    total = np.zeros(len(EDGES))
    wrench = np.empty(6)
    gravity = model.opt.gravity
    for k,contact in enumerate(data.contact):
        if contact.efc_address<0 or desk not in contact.geom:
            continue
        mj.mj_contactForce(model,data,k,wrench)
        force = contact.frame.reshape(3,3).T@wrench[:3]
        mass = (1 if contact.geom[0]==desk else -1)*1000*(force@-gravity)/(gravity@gravity)
        total[np.asarray(EDGES)>=(contact.pos[0]-v.CAM[0])*1000] += mass
    return total


class Observer(t.Observer):
    def measure_grip(self,obs,paths,mode):
        self.regions = []
        run = super().measure_grip(obs,paths,mode)
        run["regions"] = np.mean(np.reshape(self.regions,(-1,10,len(EDGES))),axis=1).T.tolist()
        return run

    def contact_sample(self,phase):
        result = super().contact_sample(phase)
        if phase=="approach":
            self.regions.append(integrate(self.m,self.d,self.desk))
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
    result["regions"] = r.pop("regions")
    result["edge_mm"] = rightmost(j.d.c.t.f.a.decode(row["frames"][0]))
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


def guard(right,edge,table,arm):
    accepted = right is not None and np.isfinite(right) and right+3<=edge
    agreement = c.confirm(table,arm)
    return dict(table=table, confirmed=agreement, visual=table if accepted else None,
                primary=agreement if accepted else None)


def evaluate(row,model):
    valid = row.get("gate")=="admitted"
    arms = {s:g.evaluate(row,s,model)["learned"] for s in CHANNELS[:2]}
    record = dict(args=row["args"])
    for index,edge in enumerate(EDGES):
        x = record[str(edge)] = {}
        table = None
        x["lost_g"] = None
        if valid:
            scale = row["regions"][index]
            x["lost_g"] = float(np.mean(np.subtract(row["scale"][20:70],scale[20:70])))
            obs = dict(args=row["args"],scale=scale)
            table = t.decide(*t.sample(obs,"stress"),row["plan"]["approach"])["light"]
        for stream in CHANNELS:
            arm = arms["stress" if stream=="stress" else "shared_drift"]
            x[stream] = guard(row.get("edge_mm"),edge+15*(stream=="misaligned"),table,arm)
    return record


def summarize(cases,edge,stream):
    pairs = [(x["args"][-2],x[str(edge)]) for x in cases]
    z = {m:t.counts([(mass,r[stream][m]) for mass,r in pairs]) for m in MODES}
    lost = [r for _,r in pairs if r["lost_g"] is not None and r["lost_g"]>5.]
    z.update(lost=len(lost), leaked=sum(r[stream]["primary"] is True for r in lost))
    return z


def gate(n,physics,totals):
    if physics["strict"]!=n:
        return False
    for edge in EDGES:
        for s in CHANNELS[:2]:
            z = totals[str(edge)][s]
            if z["leaked"] or z["primary"]["heavy_as_light"]:
                return False
            if z["primary"]["light"] < {12:0,28:1,55:n/4}[edge]:
                return False
    return True


def analyze(rows,split):
    if [tuple(r["args"]) for r in rows]!=jobs(split):
        raise ValueError("cohort drift")
    for a,b in zip(rows[::2],rows[1::2],strict=True):
        if any(a.get(k)!=b.get(k) for k in ("frames","edge_mm","candidate","gate","path_hash")):
            raise ValueError("surface plan drift")
    model = g.model()
    cases = [evaluate(x,model) for x in rows]
    physics = {k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
               for k in ("success","strict","alarm","collision","high","released")}
    totals = {str(e):{s:summarize(cases,e,s) for s in CHANNELS} for e in EDGES}
    if split=="holdout":
        draws = np.random.default_rng(931).integers(12,size=(10000,12))
        for edge in EDGES:
            for s in CHANNELS:
                blocks = np.array([summarize([x for x in cases if x["args"][4]==k],edge,s)["primary"]["light"]
                                   for k in SEEDS[split]])
                totals[str(edge)][s]["interval"] = np.quantile(blocks[draws].sum(1),[.025,.975]).tolist()
    return dict(cases=cases,physics=physics,totals=totals,passed=gate(len(rows),physics,totals))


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
        row = simulate(("dev","box",35,43,9319000,135,1.), True)
        root.mkdir(parents=True, exist_ok=True)
        j.old.dump(root/"smoke.json", {k:row[k] for k in ("args","parity","trajectory","outcome")})
        print("control parity", row["parity"], "standard", t.standard())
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
