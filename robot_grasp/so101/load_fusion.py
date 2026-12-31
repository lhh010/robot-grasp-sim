"""Paired vertical support and joint torque signals on a shared causal grid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import joint_redundancy as r

e, j = r.e, r.j
ROOT = Path("experiments/load_fusion")
SEEDS = {"dev":range(9231000,9231004), "holdout":range(9230100,9230112)}
OBJECTS = {"dev":(("box",36,42), ("box",47,52), ("cylinder",44,50)),
           "holdout":(("box",34,40), ("box",43,49), ("box",52,57),
                      ("cylinder",40,46), ("cylinder",49,55))}
TIMES = e.TIMES
STREAMS = e.STREAMS+("shared_drift",)
RULES = ("joint","pads","fusion")


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in j.old.MASSES for mu in j.old.SURFACES[split]]


class Observer(j.Observer):
    def execute(self, paths):
        self.vertical = []
        self.pad_ids = {int(g):list(self.arm.fingers).index(int(self.m.geom_bodyid[g])) for g in self.pad}
        if set(self.pad_ids.values()) != {0,1}:
            raise ValueError("finger map")
        return super().execute(paths)

    def contact_sample(self, phase):
        z = super().contact_sample(phase)
        if phase in ("approach","lower","close","lift") and (self.steps-1)%10 == 0:
            if self.joint_samples[-1][:2] != [self.steps,phase]:
                raise ValueError("sensor phase mismatch")
            force = j.old.observe(self.m,self.d,self.pad_ids)
            self.vertical.append(force[:,2].tolist())
        return z

    def measure_grip(self,obs,paths,mode):
        run = super().measure_grip(obs,paths,mode)
        if len(self.vertical) != len(run["joints"]):
            raise ValueError("incomplete sensor pair")
        run["vertical"] = self.vertical
        return run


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



def source(row, stream):
    shared = stream=="shared_drift"
    samples, keep = r.source(row, "stress" if shared else stream)
    _, shape,w,h,seed,_,_ = row["args"]
    rng = np.random.default_rng([9230,seed,w,h,int(shape=="box")])
    factor = 2 if stream in ("stress","drift","shared_drift") else 1
    noise = factor*(rng.normal(0.,np.hypot(.04,.02),(500,2))+rng.normal(0.,.025,2))
    if stream=="ideal":
        noise[:] = 0.
    slope = np.clip(rng.normal(0.,.015,2),-.03,.03) if stream=="drift" else np.zeros(2)
    if shared:
        slope[:] = -.02
    for i, (step,phase,tau,jac,accel) in samples.items():
        time = (step-1)*.002
        pads = np.asarray(row["vertical"][i])+noise[i]+time*slope
        if shared:
            tau = tau-.004*time*9.81*jac
        if stream=="contaminated" and phase=="lower":
            pads[0] += .25
        samples[i] = (step,phase,tau,jac,accel,pads)
    return samples, keep


def estimate(values):
    values = np.array(values)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite sensor")
    return dict(center=float(np.median(values)), upper=float(j.conservative(values)))


def score(data, plan, deadline):
    ref = [x for x in data if x[1]=="lower" and plan["lower"]-500 < x[0] <= plan["lower"]]
    lift = [x for x in data if x[1]=="lift" and 20<=x[0]-plan["close"]<=100
            and x[0]+21<=deadline+1 and x[3]@x[3]>=.15**2 and abs(x[4])<=2.]
    z = dict(n=len(lift),ref_n=len(ref),joint=None,pads=None,fusion=None)
    if len(lift)<3 or len(ref)<16:
        return z
    bias = np.median([x[2] for x in ref],axis=0)
    offset = np.median([x[5] for x in ref],axis=0)
    joint = np.array([j.apparent(x[2]-bias,x[3])*9.81/(9.81+x[4]) for x in lift])
    pads = np.array([np.sum(x[5]-offset)/(9.81+x[4]) for x in lift])
    if max(abs(bias))<=.08:
        z["joint"] = estimate(joint)
    if max(abs(offset))<=.15:
        z["pads"] = estimate(pads)
    if z["joint"] and z["pads"]:
        z["fusion"] = estimate(.8*joint+.2*pads)
    return z


def evaluate(row,stream):
    out = {}
    if row.get("gate")!="admitted":
        return {str(ms):dict.fromkeys(RULES) for ms in TIMES}
    samples, keep = source(row,stream)
    plan = row["plan"]
    end = min(x for x in (row["abort"],row["early_open"],plan["lift"]) if x is not None)
    for ms in TIMES:
        deadline = plan["close"]+ms//2
        if deadline+1>=end:
            out[str(ms)] = dict.fromkeys(RULES)
            continue
        data, arrivals, _ = r.recover(samples,keep,3,deadline)
        if any(v>deadline+1 for v in arrivals.values()):
            raise ValueError("future sample")
        z = score(data,plan,deadline)
        original = e.score([x[:5] for x in data],plan,deadline)
        if (z["joint"] or {}).get("upper") != original["upper"]:
            raise ValueError("joint score drift")
        out[str(ms)] = z
    return out


def stats(cases,stream,ms,mode):
    obs = [(x["args"][-2],x[stream][str(ms)][mode]) for x in cases]
    return dict(light=sum(m==135 and z is not None and z["upper"]<.145 for m,z in obs),
                heavy_as_light=sum(m==155 and z is not None and z["upper"]<.145 for m,z in obs),
                missing=sum(z is None for _,z in obs))


def gate(result):
    if result["totals"]["shared_drift"]["240"]["fusion"]["heavy_as_light"]:
        return False
    return e.gate(dict(n=result["n"],physics=result["physics"],totals={
        s:{"240":{"upper":v["240"]["fusion"]}} for s,v in result["totals"].items()}))


def analyze(rows, split):
    if [tuple(r["args"]) for r in rows] != jobs(split):
        raise ValueError("cohort drift")
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        if any(left.get(k)!=right.get(k) for k in ("status","frames","candidate","gate","path_hash")):
            raise ValueError("surface changed plan")
    cases = [dict(args=r["args"], **{s:evaluate(r,s) for s in STREAMS}) for r in rows]
    totals = {s:{str(ms):{rule:stats(cases,s,ms,rule) for rule in RULES} for ms in TIMES} for s in STREAMS}
    physics = {k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
               for k in ("success","strict","alarm","collision","high","released")}
    result = dict(cases=cases, totals=totals, physics=physics, n=len(rows))
    for stream in STREAMS:
        pairs = []
        for x in cases:
            z = x[stream]["240"]
            if z["fusion"]:
                pairs.append([z[k]["center"]-x["args"][-2]/1000 for k in ("joint","pads")])
        totals[stream]["error_corr"] = (float(np.corrcoef(np.array(pairs).T)[0,1])
            if len(pairs)>1 and np.all(np.std(pairs,axis=0)>0) else None)
    result["passed"] = gate(result)
    if split == "holdout":
        indices = np.random.default_rng(923).integers(12,size=(10000,12))
        for stream in STREAMS:
            for mode in RULES:
                vals = np.array([stats([x for x in cases if x["args"][4]==k],stream,240,mode)["light"]
                                 for k in SEEDS[split]])
                if mode=="joint":
                    baseline = vals
                for key,v in (("coverage",vals),("vs_joint",vals-baseline)):
                    totals[stream]["240"][mode][key+"_interval"] = np.quantile(
                        v[indices].sum(axis=1),[.025,.975]).tolist()
    return result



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
        row = simulate(("dev","box",36,42,9239001,135,1.), True)
        root.mkdir(parents=True, exist_ok=True)
        j.old.dump(root/"smoke.json", {k:row[k] for k in ("args","parity","trajectory","outcome")})
        print("control parity", row["parity"])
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
