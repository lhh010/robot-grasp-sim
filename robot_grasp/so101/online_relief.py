"""Causal 0.95 to 0.90 N lift step in paired, isolated MuJoCo trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import adaptive_probe as a

b = a.b
j = b.j
ROOT = Path("experiments/online_relief")
PROBE = a.ROOT/"probe.xz"
SEEDS = {"dev":range(9341000,9341004), "holdout":range(9340100,9340112)}
OBJECTS = {"dev":(("box",36,43), ("box",48,54), ("cylinder",44,50)),
           "holdout":(("box",33,40), ("box",43,50), ("box",52,58),
                      ("cylinder",40,47), ("cylinder",49,56))}
MODES = ("fixed","adaptive")
CUT = 121


def jobs(split):
    return [(split,s,w,h,k,m,mu) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in j.old.MASSES for mu in j.old.SURFACES[split]]


@lru_cache(None)
def calibration(seed):
    probe = json.loads(lzma.decompress(PROBE.read_bytes()))
    return a.calibrations(probe,seed)[-1]["vote"]["edge"]


@lru_cache(None)
def model():
    return b.g.model()


def decision(obs):
    limit = obs["plan"]["close"]+CUT
    if (obs["args"][-2:]!=[None,None] or not obs["trace"] or len(obs["trace"])!=len(obs["vertical"]) or
            any(r[0]>limit for r in obs["trace"]) or len(obs["scale"])*10!=obs["plan"]["approach"]):
        raise ValueError("invalid sensor prefix")
    est = b.g.evaluate(dict(obs,gate="admitted",abort=None,early_open=None),"shared_drift",model())
    scale = b.t.decide(*b.t.sample(obs,"stress"),obs["plan"]["approach"])
    edge = calibration(obs["args"][4])
    joint = b.c.confirm(scale["light"],est["learned"])
    light = a.e.decide(obs["edge_mm"],edge,joint)
    return dict(edge=edge,arm=est["learned"],table=scale,light=light,step=limit,
                last=est.get("latest_arrival"))


class Trial(b.Observer):
    active = False
    right = None

    def measure_grip(self,obs,paths,mode):
        self.record = None
        self.prefix_hash = hashlib.sha256()
        self.post = []
        run = super().measure_grip(obs,paths,mode)
        run.update(record=self.record,prefix=self.prefix_hash.hexdigest(),post=self.post,
                   impulse=self.normal_integral)
        return run

    def contact_sample(self,phase):
        result = super().contact_sample(phase)
        limit = self.planned["close"]+CUT
        if self.steps<=limit:
            for x in (self.d.qpos,self.d.qvel,self.d.ctrl):
                self.prefix_hash.update(x.astype("<f8").tobytes())
        if self.active and phase=="lift" and self.steps==limit:
            split,shape,w,h,k,_ = self.scene_args
            obs = dict(args=[split,shape,w,h,k,None,None],plan=dict(self.planned),
                       trace=list(self.joint_samples),vertical=list(self.vertical),edge_mm=self.right,
                       scale=np.mean(np.asarray(self.regions)[:,-1].reshape(-1,10),axis=1).tolist())
            answer = decision(obs)
            self.record = dict(obs=obs,answer=answer)
            if answer["light"] is True:
                self.nominal = self.expected_high_drive = .90
        if phase in ("lift","carry","place") and self.steps>limit:
            self.post.append((-self.signs*self.d.qfrc_actuator[self.dofs]).tolist())
        return result


def simulate(args,parity=False):
    result = dict(args=args)
    class Device(Trial):
        surface = args[-1]
    for mode in MODES:
        Device.active = mode=="adaptive"
        row = j.a.simulate(args[:6],Device,("drive95",))
        arm = row["results"].get("drive95",{})
        frames = [j.d.c.t.f.a.decode(x) for x in row["frames"]]
        meta = dict(frames=[j.d.c.t.f.a.sha(x) for x in frames],candidate=row["decision"]["candidate"],
                    gate=arm.get("status"),path=arm.get("path_hash"))
        if Device.active and meta!=result["meta"]:
            raise ValueError("paired observations or paths differ")
        result["meta"] = meta
        Device.right = b.rightmost(frames[0])
        if meta["gate"]!="admitted":
            continue
        r = j.a.run_of(row,"drive95")
        j.d.verify(r,r,"drive95")
        for key,value in (("box_finger",args[-1]),("box_desk",1.6)):
            if r["contacts"].get(key,0) and r["mixed"].get(key)!=value:
                raise ValueError("contact coefficients")
        if parity and mode=="fixed":
            ref = j.a.simulate(args[:6],b.Observer,("drive95",))
            if r["trajectory"]!=j.a.run_of(ref,"drive95")["trajectory"]:
                raise ValueError("baseline drift")
            result["parity"] = True
        result[mode] = dict(**j.a.outcome(r),impulse=r["impulse"],prefix=r["prefix"],
                            trajectory=r["trajectory"],post=r["post"])
        if mode=="adaptive":
            result["record"] = r["record"]
            result["depth"] = row["frames"][0]
            result["edge_mm"] = Device.right
    return result

def check(row):
    item = dict(args=row["args"],changed=False)
    if row["meta"]["gate"]!="admitted":
        return item
    ref,act = row["fixed"],row["adaptive"]
    if ref["prefix"]!=act["prefix"]:
        raise ValueError("different physics before action")
    depth = j.d.c.t.f.a.decode(row["depth"])
    if j.d.c.t.f.a.sha(depth)!=row["meta"]["frames"][0] or b.rightmost(depth)!=row["edge_mm"]:
        raise ValueError("depth drift")
    rec = row["record"]
    if rec is not None:
        obs = rec["obs"]
        if obs["args"][:5]!=list(row["args"][:5]) or obs["edge_mm"]!=row["edge_mm"]:
            raise ValueError("wrong trial")
        answer = decision(obs)
        if answer!=rec["answer"] or (answer["last"] or 0)>answer["step"]:
            raise ValueError("online replay drift")
        item["changed"] = answer["light"] is True
        item["decision"] = answer
    if not item["changed"] and ref["trajectory"]!=act["trajectory"]:
        raise ValueError("unselected trajectory changed")
    for mode in MODES:
        r = row[mode]
        target = .90 if item["changed"] and mode=="adaptive" else .95
        if (r["strict"] and not r["post"]) or not np.allclose(r["post"],target,rtol=0,atol=1e-9):
            raise ValueError("wrong applied force")
        item[mode] = {k:v for k,v in r.items() if k not in ("post","prefix","trajectory")}
    return item


def group(cases):
    totals = dict(n=len(cases),light_steps=0,heavy_steps=0)
    for x in cases:
        if x["changed"]:
            totals["heavy_steps" if x["args"][-2]==155 else "light_steps"]+=1
    for mode in MODES:
        totals[mode] = {k:sum(bool(r.get(mode,{}).get(k)) for r in cases)
                        for k in ("success","strict","collision","alarm","high","released")}
    both = [r for r in cases if all(r.get(m,{}).get("strict") for m in MODES)]
    totals["common"] = len(both)
    totals["regressed"] = totals["fixed"]["strict"]-len(both)
    totals["rescued"] = totals["adaptive"]["strict"]-len(both)
    totals["delta"] = None
    if both:
        for m in MODES:
            for k in ("peak","impulse"):
                totals[m][k] = float(np.mean([r[m][k] for r in both]))
        totals["delta"] = 100*(totals["adaptive"]["impulse"]/totals["fixed"]["impulse"]-1)
    return totals


def gate(z):
    return (all(z[m]["strict"]==z["n"] and not z[m]["collision"] and not z[m]["high"]
                and not z[m]["alarm"] and z[m]["released"]==z["n"] for m in MODES)
            and not z["heavy_steps"] and z["light_steps"]>=z["n"]/4
            and z["delta"] is not None and z["delta"]<=-1 and z.get("interval",[-1])[-1]<0)


def analyze(rows,split):
    if [tuple(r["args"]) for r in rows]!=jobs(split):
        raise ValueError("cohort drift")
    if any(x["meta"]!=y["meta"] for x,y in zip(rows[::2],rows[1::2],strict=True)):
        raise ValueError("surface planning mismatch")
    cases = [check(r) for r in rows]
    z = group(cases)
    if split=="holdout" and z["common"]:
        totals = np.array([[sum(r[m]["impulse"] for r in cases if r["args"][4]==k
                                and all(r.get(n,{}).get("strict") for n in MODES))
                            for m in MODES] for k in SEEDS[split]])
        draws = np.random.default_rng(934).integers(12,size=(10000,12))
        ref,act = totals[draws].sum(1).T
        ok = ref>0
        z["interval"] = np.quantile(100*(act[ok]/ref[ok]-1),[.025,.975]).tolist()
    groups = {f"{s}_{w}_{h}_{m}":group([r for r in cases if tuple(r["args"][1:4])==(s,w,h)
                                      and r["args"][-2]==m])
              for s,w,h in OBJECTS[split] for m in j.old.MASSES}
    return dict(cases=cases,totals=z,groups=groups,passed=gate(z))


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
        row = simulate(("dev","box",36,43,9349000,135,1.), True)
        root.mkdir(parents=True, exist_ok=True)
        j.old.dump(root/"smoke.json", {k:row[k] for k in ("args","parity","meta")})
        print("control parity", row["parity"], "step", check(row)["changed"])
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
    print(summary["totals"], "passed", summary["passed"])


if __name__ == "__main__":
    main()
