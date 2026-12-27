"""One causal SO-101 grip update from simulated pad shear."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

import mujoco as mj
import numpy as np

from robot_grasp.robots import novel_physics as p

DIMS = {"dev": ((51,24,19),(55,27,20),(61,32,22),(65,36,24)),
        "holdout": ((50,23,18),(55,26,20),(58,30,21),(62,33,22),(69,38,26))}
SEEDS = {"dev": range(6031000,6031004), "holdout": range(6030100,6030112)}
MODES = ("low","high","shear")
LOW,HIGH = .60,.75


def boost(samples):
    if len(samples)!=5 or not np.isfinite(samples).all() or min(samples)<0:
        raise ValueError("invalid shear samples")
    return bool(np.median(samples[-3:])>.735)


def pad_shear(m,d,pads):
    force = np.empty(6)
    total = 0.
    for j,c in enumerate(d.contact):
        if c.efc_address<0 or not any(g in pads for g in c.geom):
            continue
        mj.mj_contactForce(m,d,j,force)
        total += float(np.hypot(force[1],force[2]))
    return total


class ShearTrial(p.PhysicalTrial):
    def measure_grip(self,obs,paths,mode):
        self.mode = mode
        self.shear = []
        self.high_steps = 0
        self.hold_steps = 0
        record = super().measure_grip(obs,paths,HIGH if mode=="high" else LOW)
        record.update(mode=mode,shear_N=self.shear,high_steps=self.high_steps,
                      hold_steps=self.hold_steps,end_grip=self.nominal)
        return record

    def closing_effort(self,grip,i):
        self.high_steps += int(self.nominal==HIGH)
        self.hold_steps += 1
        return super().closing_effort(grip,i)

    def contact_sample(self,phase):
        sample = super().contact_sample(phase)
        if phase=="lift" and self.count[phase] in (10,20,30,40,50):
            self.shear.append(pad_shear(self.m,self.d,self.pad))
            if self.count[phase]==50 and self.should_boost():
                self.nominal = HIGH
        return sample

    def should_boost(self):
        return self.mode=="shear" and boost(self.shear)


def block(job):
    collect_block(job,DIMS,SEEDS,ShearTrial,MODES)


def collect_block(job,dims,seeds,trial_type,modes,*,physics=p.PHYSICS,shape="box"):
    split,i,j,out = job
    vision = p.pick.vision
    item = vision.Fixture(f"{split}_{i}",shape,dims[split][i])
    m = vision.scene(item)
    p.pick.physics(m,m.geom("desk").id,m.geom("shape").id)
    d = mj.MjData(m)
    trial = trial_type("so101",item)
    rows = []
    with mj.Renderer(m,height=vision.PIXELS,width=vision.PIXELS) as renderer:
        for s in seeds[split][j:j+2]:
            obs = p.pick.observed_fixture(item,s,m,d,renderer)
            if shape!="box":
                obs["shape"] = shape
            rows.append(dict(input=obs,arms={"so101":p.run_arm(trial,obs,grips=modes,physics=physics)}))
    raw = json.dumps(rows,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    (out/f"{item.key}-{j:02}.json.gz").write_bytes(gzip.compress(raw,mtime=0))


def collect(split,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(split,i,j,out) for i in range(len(DIMS[split])) for j in range(0,len(SEEDS[split]),2)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def validate(rows,split):
    expected = {(f"{split}_{i}",s):dims for i,dims in enumerate(DIMS[split]) for s in SEEDS[split]}
    p.validate_pairs(rows,expected,arms=("so101",),grips=(LOW,HIGH,LOW))
    for row in rows:
        for group in row["arms"]["so101"]["values"].values():
            low,high,adaptive = group
            if tuple(r["mode"] for r in group)!=MODES:
                raise ValueError("wrong policy order")
            if low["windows"]!=adaptive["windows"] or low["shear_N"]!=adaptive["shear_N"]:
                raise ValueError("intervention before decision")
            for r in group:
                detected = boost(r["shear_N"])
                active = r is high or (r is adaptive and detected)
                expected_steps = (2310 if r is high else 1850) if active else 0
                if (r["hold_steps"]!=2310 or r["high_steps"]!=expected_steps
                        or r["end_grip"]!=(HIGH if active else LOW)):
                    raise ValueError("unexpected action duration")
            if not adaptive["high_steps"] and adaptive["result"]!=low["result"]:
                raise ValueError("no-op changed trajectory")


def describe(groups,modes=MODES):
    out = {}
    scores = {}
    for mode,col in zip(modes,zip(*groups)):
        flags = scores[mode] = list(map(p.flags,col))
        counts = {k:sum(x[k] for x in flags) for k in flags[0]}
        counts["high_count"] = sum(r["high_steps"]>0 for r in col if r)
        counts["high_seconds"] = sum(r["high_steps"] for r in col if r)*p.pick.bench.DT
        out[mode] = counts
    paired = {}
    for baseline in modes[:-1]:
        pairs = list(zip(scores[baseline],scores[modes[-1]]))
        paired[baseline] = {k:dict(new=sum(b[k] and not a[k] for a,b in pairs),
                                   removed=sum(a[k] and not b[k] for a,b in pairs)) for k in pairs[0][0]}
    return dict(n=len(groups),modes=out,paired=paired)


def summarize(rows,split):
    validate(rows,split)
    groups = {k:[r["arms"]["so101"]["values"].get(k,[None]*3) for r in rows] for k in p.PHYSICS}
    return dict(all=describe([g for v in groups.values() for g in v]),
                by_physics={k:describe(v) for k,v in groups.items()})


if __name__=="__main__":
    from robot_grasp.robots.heavy_lift import run_cli
    run_cli(__doc__,DIMS,collect,summarize)
