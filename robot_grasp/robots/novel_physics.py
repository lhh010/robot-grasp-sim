"""Mass/friction pairs at identical visible geometry, observations and plans."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots import novel_force_calibration as cal

pick = cal.pick
DIMS = {"dev": ((52,23,18),(47,26,19),(59,30,21),(63,36,23)),
        "holdout": ((49,24,18),(55,25,19),(60,28,20),(57,32,22),(65,38,25))}
SEEDS = {"dev": range(6001000,6001004), "holdout": range(6000100,6000112)}
PHYSICS = {f"{g}g_mu{mu}":(g/1000,mu) for g in (50,100) for mu in (1.,1.6)}
GRIPS = (.46,.60)


class PhysicalTrial(cal.Calibration):
    def __init__(self,arm,item):
        super().__init__(arm,item)
        self.base_mass = float(self.m.body_mass[self.body])
        self.base_inertia = self.m.body_inertia[self.body].copy()
        self.finger_geoms = {g for g in range(self.m.ngeom)
                             if self.m.geom_bodyid[g] in self.arm.fingers}

    def configure(self,mass,mu):
        m = self.m
        m.body_mass[self.body] = mass
        m.body_inertia[self.body] = self.base_inertia*(mass/self.base_mass)
        m.geom_friction[self.desk,0] = 1.6
        m.geom_friction[self.object_geom,0] = mu
        mj.mj_setConst(m,self.d)
        self.mu = mu

    def execute(self,paths):
        self.contacts = Counter()
        self.mixed = {}
        return super().execute(paths)

    def contact_sample(self,phase):
        sample = super().contact_sample(phase)
        for c in self.d.contact:
            if c.efc_address<0:
                continue
            a,b = map(int,c.geom)
            if self.object_geom in (a,b):
                other = a if b==self.object_geom else b
                if other==self.desk:
                    kind,expected = "box_desk",1.6
                elif other in self.finger_geoms:
                    kind,expected = "box_finger",self.mu
                else:
                    continue
            elif self.desk in (a,b) and (a in self.finger_geoms or b in self.finger_geoms):
                kind,expected = "finger_desk",1.6
            else:
                continue
            if c.friction[0]!=expected or c.friction[1]!=expected:
                raise ValueError(f"unexpected {kind} contact friction")
            self.contacts[kind] += 1
            self.mixed[kind] = float(c.friction[0])
        return sample


def run_arm(e,obs,*,physics=PHYSICS,grips=GRIPS):
    e.reset_observation(obs)
    p = obs["candidate"]
    if p is None:
        return dict(status="no_candidate",values={})
    h = max(.013,p["tcp_z_guess_m"])
    if min(e.overlaps(obs["observation"]["top_m"],h))<.005:
        return dict(status="overlap_reject",values={})
    paths,gate = e.plan_gate(dict(p,tcp_z_guess_m=h))
    values = {}
    if gate["status"]=="admitted":
        for name,(mass,mu) in physics.items():
            e.configure(mass,mu)
            group = []
            for grip in grips:
                run = e.measure_grip(obs,paths,grip)
                run.update(contacts=dict(e.contacts),mixed=e.mixed,
                           mass=float(e.m.body_mass[e.body]),inertia=e.m.body_inertia[e.body].tolist())
                group.append(run)
            values[name] = group
    return dict(status=gate["status"],gate=gate,values=values,
                path_hash=None if paths is None else hashlib.sha256(
                    b"".join(q.astype("<f8").tobytes() for _,q in paths)).hexdigest())


def block(job):
    split,i,start,out = job
    collect_pair(f"{split}_{i}",DIMS[split][i],SEEDS[split][start:start+2],out,start)


def collect_pair(identity,dimensions,seeds,out,start):
    item = pick.vision.Fixture(identity,"box",dimensions)
    m = pick.vision.scene(item)
    pick.physics(m,m.geom("desk").id,m.geom("shape").id)
    d = mj.MjData(m)
    arms = {a:PhysicalTrial(a,item) for a in cal.ARMS}
    rows = []
    with mj.Renderer(m,height=pick.vision.PIXELS,width=pick.vision.PIXELS) as renderer:
        for seed in seeds:
            obs = pick.observed_fixture(item,seed,m,d,renderer)
            rows.append(dict(input=obs,arms={a:run_arm(e,obs) for a,e in arms.items()}))
    raw = json.dumps(rows,allow_nan=False,separators=(",",":"),sort_keys=True).encode()
    (out/f"{item.key}-{start:02}.json.gz").write_bytes(gzip.compress(raw,mtime=0))


def collect(split,out,workers):
    out.mkdir(exist_ok=True,parents=True)
    jobs = [(split,i,j,out) for i in range(len(DIMS[split])) for j in range(0,len(SEEDS[split]),2)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def validate(rows,split):
    expected = {(f"{split}_{i}",s):dims for i,dims in enumerate(DIMS[split]) for s in SEEDS[split]}
    validate_pairs(rows,expected)


def validate_pairs(rows,expected,*,arms=cal.ARMS,physics=PHYSICS,grips=GRIPS,shape="box"):
    if shape not in ("box","cylinder"):
        raise ValueError("unsupported inertia")
    keys = [(r["input"]["identity"],r["input"]["seed"]) for r in rows]
    if set(keys)!=set(expected) or len(keys)!=len(expected):
        raise ValueError("incomplete physical cohort")
    for key,row in zip(keys,rows):
        if tuple(row["input"]["dimensions_mm"])!=expected[key] or set(row["arms"])!=set(arms):
            raise ValueError("identity mismatch")
        size = np.square(np.array(expected[key])/1000)
        for arm,a in row["arms"].items():
            if a["status"]!="admitted":
                if a["values"] or a["status"] not in ("ik_reject","geometry_reject","overlap_reject","no_candidate"):
                    raise ValueError("invalid rejection")
                continue
            if set(a["values"])!=set(physics) or not a["path_hash"]:
                raise ValueError("missing arm comparison")
            initial = set()
            for name,(mass,mu) in physics.items():
                runs = a["values"][name]
                if tuple(r["grip"] for r in runs)!=grips:
                    raise ValueError("invalid grip pair")
                for r in runs:
                    initial.add(r["initial"])
                    inertia = mass*(size.sum()-size)/12
                    if shape=="cylinder":
                        radial = mass*(3*size[0]/4+size[2])/12
                        inertia = [radial,radial,mass*size[0]/8]
                    if r["mass"]!=mass or not np.allclose(r["inertia"],inertia,atol=1e-14,rtol=0):
                        raise ValueError("incorrect mass or inertia")
                    coeff = {"box_desk":1.6,"finger_desk":1.6,"box_finger":mu}
                    if ("box_desk" not in r["contacts"] or set(r["mixed"])!=set(r["contacts"])
                            or any(v!=coeff.get(k) or r["contacts"][k]<=0 for k,v in r["mixed"].items())):
                        raise ValueError("incorrect mixed friction")
                    result = r["result"]
                    placed = pick.support.placement(result["settle"],result["release"]["released"])
                    if placed!=result["placement"] or result["success"]!=bool(result["lift"] and placed and not result["collision"]):
                        raise ValueError("invalid outcome")
                    for phase in ("close","lift"):
                        w = r["windows"][phase]
                        if len(w)!=cal.WINDOW or any(x["drive"]!=[r["grip"]]*2 for x in w):
                            raise ValueError("incomplete drive record")
                        if not np.isfinite([[x[k] for k in cal.FIELDS] for x in w]).all():
                            raise ValueError("nonfinite force")
            if len(initial)!=1:
                raise ValueError("unpaired starting state")


def flags(run):
    if run is None:
        return dict(strict=False,lift=False,collision=False,high_load=False,
                    release_failure=False,reject=True,finger_desk=False)
    r = run["result"]
    return dict(strict=r["success"],lift=r["lift"],collision=r["collision"],
                high_load=r["peak_finger_N"]>2,release_failure=not r["release"]["released"],
                reject=False,finger_desk="finger_desk" in run["contacts"])


def group(pairs):
    left,right = zip(*pairs)
    a,b = [list(map(flags,x)) for x in (left,right)]
    out = dict(n=len(pairs),paired={k:dict(new=sum(y[k] and not x[k] for x,y in zip(a,b)),
                                          removed=sum(x[k] and not y[k] for x,y in zip(a,b))) for k in a[0]})
    out["oracle"] = sum(x["strict"] or y["strict"] for x,y in zip(a,b))
    for g,values,scores in zip(GRIPS,(left,right),(a,b)):
        result = {k:sum(v[k] for v in scores) for k in scores[0]}
        for phase in ("close","lift"):
            windows = [run["windows"][phase] for run in values if run]
            result[phase+"_bilateral"] = sum(bool(np.min(cal.mean_pad(w))>.01) for w in windows)
            result[phase+"_no_contact"] = sum(max(max(x["normal"]) for x in w)<=.01 for w in windows)
        out[str(g)] = result
    return out


def describe(rows):
    report = {}
    for arm in cal.ARMS:
        groups = {name:[r["arms"][arm]["values"].get(name,[None,None]) for r in rows] for name in PHYSICS}
        report[arm] = {k:group(v) for k,v in groups.items()}
        report[arm]["all"] = group([p for pairs in groups.values() for p in pairs])
    return report


def summarize(rows,split):
    validate(rows,split)
    return dict(split=split,totals=describe(rows),
        by_identity={k:describe([r for r in rows if r["input"]["identity"]==k])
                     for k in sorted({r["input"]["identity"] for r in rows})},
        by_seed={str(s):describe([r for r in rows if r["input"]["seed"]==s]) for s in SEEDS[split]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=SEEDS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    ns = parser.parse_args()
    ns.out.mkdir(exist_ok=True,parents=True)
    if not ns.read:
        collect(ns.split,ns.out,ns.workers)
    result = summarize(cal.load(ns.read or ns.out),ns.split)
    (ns.out/"summary.json").write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n",
                                       encoding="utf8",newline="\n")


if __name__=="__main__":
    main()
