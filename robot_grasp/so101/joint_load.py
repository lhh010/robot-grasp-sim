"""Offline joint torque screening against a simultaneous empty-arm reference."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import tactile_stable_load as old

d, a = old.d, old.a
ROOT = Path("experiments/joint_load")
SEEDS = {"dev": range(9201000, 9201004), "holdout": range(9200100, 9200112)}
OBJECTS = {"dev": (("box",36,41), ("box",48,52), ("cylinder",45,49)),
           "holdout": (("box",34,38), ("box",43,48), ("box",53,56),
                       ("cylinder",41,45), ("cylinder",50,54))}
STREAMS = ("nominal", "stress", "drift", "ideal", "missing", "contaminated")
TIMES = (600, 800, 1000)
RULES = ("raw", "corrected", "upper")


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in old.MASSES for mu in old.SURFACES[split]]


class Observer(d.Trial):
    surface = 1.

    def configure(self, mass, mu):
        super().configure(mass, self.surface)

    def measure_grip(self, obs, paths, mode):
        self.joint_samples = []
        r = super().measure_grip(obs, paths, mode)
        r["joints"] = self.joint_samples
        return r

    def execute(self, paths):
        m, data, arm = self.m, self.d, self.arm
        if (arm.n != 5 or m.opt.timestep != .002 or
                m.opt.integrator != mj.mjtIntegrator.mjINT_IMPLICITFAST):
            raise ValueError("unexpected joint model")
        ref = mj.MjData(m)
        ref.qpos[:] = data.qpos
        ref.qvel[:] = data.qvel
        ref.time = data.time
        obj = m.body_jntadr[self.body]
        if m.jnt_type[obj] != mj.mjtJoint.mjJNT_FREE:
            raise ValueError("reference requires free object")
        ref.qpos[m.jnt_qposadr[obj]] += 2.
        jac = np.empty((3,m.nv))
        original = arm.step

        def sample(q, qd, effort):
            step, phase = self.steps+1, self.phase
            tracked = phase in ("approach","lower","close","lift")
            take = tracked and (step-1)%10 == 0
            if take:
                pos = data.qpos[:5].tolist()
                vel = data.qvel[:5].tolist()
            original(q, qd, effort)
            if not tracked:
                return
            ref.ctrl[:] = data.ctrl
            mj.mj_step(m, ref)
            if abs(data.time-ref.time) > 1e-10:
                raise ValueError("reference clock drift")
            for contact in ref.contact:
                bodies = m.geom_bodyid[contact.geom]
                if self.body in bodies and any(b not in (self.body,0) and b != m.geom_bodyid[self.desk]
                                               for b in bodies):
                    raise ValueError("object reached empty arm")
            if take:
                # Same pre-integration solve for actuator forces, TCP and wrist.
                point = data.xpos[arm.hand]+data.xmat[arm.hand].reshape(3,3)@arm.tcp
                mj.mj_jac(m, data, jac, None, point, arm.hand)
                self.joint_samples.append([step, phase, pos, vel, float(data.xpos[arm.hand,2]),
                                     data.qfrc_actuator[:5].tolist(), ref.qfrc_actuator[:5].tolist(),
                                     jac[2,:5].tolist()])
        arm.step = sample
        try:
            return super().execute(paths)
        finally:
            arm.step = original


class Mu110(Observer):
    surface = 1.10


class Mu120(Observer):
    surface = 1.20


def simulate(args, parity=False):
    row = a.simulate(args[:6], {1.:Observer, 1.1:Mu110, 1.2:Mu120}[args[-1]], ("drive95",))
    result = dict(args=args, status=row["decision"]["status"], candidate=row["decision"]["candidate"],
                  frames=[d.c.t.f.a.sha(d.c.t.f.a.decode(x)) for x in row["frames"]])
    if not row["results"]:
        return result
    arm = row["results"]["drive95"]
    result.update(gate=arm["status"], path_hash=arm.get("path_hash"))
    if arm["status"] != "admitted":
        return result
    r = a.run_of(row, "drive95")
    d.verify(r, r, "drive95")
    trace = r.pop("joints")
    info = r["intervention"]
    plan = info["planned"]
    if [(x[0], x[1]) for x in trace] != [(x[0], x[1]) for x in r["telemetry"]["trace"] if x[0]<=plan["lift"]]:
        raise ValueError("sample grid")
    for name, mu in (("box_finger", args[-1]), ("box_desk", 1.6)):
        if r["contacts"].get(name, 0) and r["mixed"].get(name) != mu:
            raise ValueError("surface mismatch")
    result.update(trace=trace, plan=plan, trajectory=r["trajectory"], outcome=a.outcome(r),
                  abort=(info["abort"] or {}).get("step"), mixed=r["mixed"], drive100=r["drive100"],
                  early_open=plan["close"]+r["first"]["step"] if r["first"] else None)
    if parity:
        base = a.simulate(args[:6], d.Trial, ("drive95",))
        if r != a.run_of(base, "drive95"):
            raise ValueError("observer changed execution")
        result["parity"] = True
    return result


def packets(record, stream):
    _, shape, w, h, seed, _, _ = record["args"]
    rng = np.random.default_rng([9200, seed, w, h, int(shape=="box")])
    n = 500
    keep = rng.random(n) >= .25
    for j in range(n):
        if rng.random() < .04:
            keep[j:j+int(rng.integers(3,7))] = False
    factor = 2 if stream in ("stress", "drift") else 1
    noise = factor*(rng.normal(0., .012, (n,5))+rng.normal(0., .008, 5))
    rate = np.clip(rng.normal(0., .0015, 5), -.003, .003) if stream == "drift" else np.zeros(5)
    if stream == "ideal":
        keep[:] = True
        noise[:] = 0.
    out = []
    lower = record["plan"]["lower"]
    for j, (step, phase, _, _, _, load, empty, jac) in enumerate(record["trace"]):
        if step != 10*j+1:
            raise ValueError("nonuniform packet grid")
        reference = lower-500 < step <= lower and phase == "lower"
        if not keep[j] or (reference and stream == "missing"):
            continue
        tau = np.subtract(load, empty)+noise[j]+rate*(step-1)*.002
        if reference and stream == "contaminated":
            tau[1] += .15
        out.append((step, phase, tau, np.asarray(jac)))
    return out


def apparent(tau, jac):
    return float(tau@jac/(9.81*(jac@jac)))


def conservative(values):
    center = float(np.median(values))
    return center+2*1.4826*float(np.median(np.abs(values-center)))/np.sqrt(len(values))


def score(packets_in, lower, deadline):
    delivered = [x for x in packets_in if x[0]+21 <= deadline+1]
    refs = [x[2] for x in delivered if x[1]=="lower" and lower-500 < x[0] <= lower]
    load = [x for x in delivered if x[1]=="lift" and x[0] > deadline-200 and x[3]@x[3] >= .15**2]
    z = dict(n=len(load), ref_n=len(refs), latest=load[-1][0]+21 if load else None,
             raw=None, corrected=None, upper=None)
    if len(load)<8:
        return dict(z, reason="missing_load")
    z["raw"] = float(np.median([apparent(x[2], x[3]) for x in load]))
    if len(refs)<16:
        return dict(z, reason="missing_reference")
    bias = np.median(refs, axis=0)
    if np.max(np.abs(bias)) > .08:
        return dict(z, reason="contamination")
    values = np.array([apparent(x[2]-bias, x[3]) for x in load])
    if not np.isfinite(values).all():
        raise ValueError("nonfinite estimate")
    return dict(z, reason="valid", corrected=float(np.median(values)), upper=float(conservative(values)))


def evaluate(row, stream):
    if row.get("gate") != "admitted":
        return {str(ms):{"reason":"reject"} for ms in TIMES}
    p = packets(row, stream)
    plan = row["plan"]
    stop = min(v for v in (row["abort"], row["early_open"], plan["lift"]) if v is not None)
    out = {}
    for ms in TIMES:
        deadline = plan["close"]+ms//2
        out[str(ms)] = (score(p, plan["lower"], deadline) if deadline+1 < stop
                        else {"reason":"stopped"})
    return out


def stats(cases, stream, ms, rule):
    pairs = [(r["args"][-2], r[stream][str(ms)].get(rule)) for r in cases]
    return dict(light=sum(m==135 and v is not None and v<.145 for m,v in pairs),
                heavy_as_light=sum(m==155 and v is not None and v<.145 for m,v in pairs),
                missing=sum(v is None for _,v in pairs))


def gate(report):
    if report["physics"]["strict"] != report["n"]:
        return False
    for stream in ("nominal", "stress", "drift", "missing", "contaminated"):
        z = report["totals"][stream]["1000"]["upper"]
        if stream in ("missing", "contaminated"):
            if z["missing"] != report["n"]:
                return False
        elif z["heavy_as_light"] or z["light"] < report["n"]/(8 if stream == "drift" else 4):
            return False
    return True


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
    result["passed"] = gate(result)
    if split == "holdout":
        indices = np.random.default_rng(920).integers(12, size=(10000,12))
        for stream in ("nominal","stress","drift"):
            by_seed = np.array([stats([x for x in cases if x["args"][4]==k],stream,1000,"upper")["light"]
                                for k in SEEDS[split]])
            totals[stream]["1000"]["upper"]["light_interval"] = np.quantile(
                by_seed[indices].sum(axis=1), [.025,.975]).tolist()
    return result


def collect(task):
    path, args = task
    records = [simulate(x) for x in args]
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(d.c.t.d.c.canonical(records),preset=3))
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
        row = simulate(("dev","box",36,41,9209001,135,1.), True)
        root.mkdir(parents=True, exist_ok=True)
        old.dump(root/"smoke.json", {k:row[k] for k in ("args","parity","trajectory","outcome")})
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
        old.dump(out/"summary.json", summary)
    print(summary["physics"], "passed", summary["passed"])


if __name__ == "__main__":
    main()
