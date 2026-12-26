"""Paired in-simulator jaw calibration for Panda and SO-101."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots import novel_height_pick as pick

DIMS = {"dev": ((52,24,18),(49,28,19),(56,32,21),(61,38,25)),
        "holdout": ((54,23,18),(51,26,20),(58,29,19),(62,34,23),(67,39,26))}
SEEDS = {"dev": range(5991000,5991004), "holdout": range(5990100,5990112)}
ARMS = ("panda","so101")
GRIPS = (.35,.46,.60)
WINDOW = 50
FIELDS = ("drive","normal","inward","nonpad")


def pad_projection(normal, object_first, axis):
    return max(0., float(np.dot(-normal if object_first else normal, axis)))


class Calibration(pick.Trial):
    def __init__(self, arm, item):
        super().__init__(arm,item)
        self.nominal = pick.GRIP
        self.joints = self.m.body_jntadr[self.arm.fingers]
        self.dofs = self.m.jnt_dofadr[self.joints]
        self.signs = np.asarray(self.config.signs)
        self.pad = {g for g in range(self.m.ngeom)
                    if self.m.geom_bodyid[g] in self.arm.fingers
                    and self.m.geom_type[g]==mj.mjtGeom.mjGEOM_BOX
                    and (arm=="panda" or self.m.geom_pos[g,2]>.03)}

    def closing_effort(self, grip, i):
        return super().closing_effort(self.nominal,i)

    def contact_sample(self, phase):
        normal,desk,bad = super().contact_sample(phase)
        if phase not in self.windows:
            return normal,desk,bad
        i = self.count[phase]
        self.count[phase] += 1
        if not self.start[phase] <= i < self.start[phase]+WINDOW:
            return normal,desk,bad
        d,m = self.d,self.m
        inward,nonpad = np.zeros(2),np.zeros(2)
        force = np.empty(6)
        for j,c in enumerate(d.contact):
            if c.efc_address<0 or self.object_geom not in c.geom:
                continue
            first = c.geom[0]==self.object_geom
            g = int(c.geom[1] if first else c.geom[0])
            body = int(m.geom_bodyid[g])
            if body not in self.arm.fingers:
                continue
            side = self.arm.fingers.index(body)
            mj.mj_contactForce(m,d,j,force)
            if g in self.pad:
                axis = -self.signs[side]*d.xaxis[self.joints[side]]
                inward[side] += force[0]*pad_projection(c.frame[:3],first,axis)
            else:
                nonpad[side] += force[0]
        n = self.arm.n
        ctrl = d.ctrl[n:]
        limits = m.actuator_forcerange[n:]
        af = d.actuator_force[n:]
        saturated = np.any((m.actuator_forcelimited[n:]!=0) &
                           ((af<=limits[:,0]) | (af>=limits[:,1])))
        self.windows[phase].append(dict(ctrl=ctrl.tolist(),drive=(-self.signs*d.qfrc_actuator[self.dofs]).tolist(),
            normal=normal.tolist(),inward=inward.tolist(),nonpad=nonpad.tolist(),
            saturated=bool(saturated or np.any(ctrl<=-1.2) or np.any(ctrl>=2.))))
        return normal,desk,bad

    def execute(self, paths):
        self.windows = {"close":[],"lift":[]}
        self.start = {"close":len(dict(paths)["close"])-1-WINDOW,"lift":0}
        self.count = dict.fromkeys(self.windows,0)
        return super().execute(paths)

    def measure_grip(self, obs, paths, grip):
        self.reset_observation(obs)
        self.nominal = grip
        result = self.execute(paths)
        return dict(grip=grip,initial=self.initial_hash,result=result,windows=self.windows)


def run_arm(e, obs):
    e.reset_observation(obs)
    p = obs["candidate"]
    if p is None:
        return dict(status="no_candidate",runs=[])
    h = max(.013,p["tcp_z_guess_m"])
    if min(e.overlaps(obs["observation"]["top_m"],h))<.005:
        return dict(status="overlap_reject",runs=[])
    paths,gate = e.plan_gate(dict(p,tcp_z_guess_m=h))
    runs = [e.measure_grip(obs,paths,g) for g in GRIPS] if gate["status"]=="admitted" else []
    return dict(status=gate["status"],gate=gate,height=h,runs=runs)


def block(job):
    split,i,start,out = job
    item = pick.vision.Fixture(f"{split}_{i}","box",DIMS[split][i])
    model = pick.vision.scene(item)
    pick.physics(model,model.geom("desk").id,model.geom("shape").id)
    data = mj.MjData(model)
    arms = {arm:Calibration(arm,item) for arm in ARMS}
    rows = []
    with mj.Renderer(model,height=pick.vision.PIXELS,width=pick.vision.PIXELS) as renderer:
        for seed in SEEDS[split][start:start+2]:
            obs = pick.observed_fixture(item,seed,model,data,renderer)
            rows.append(dict(input=obs,arms={k:run_arm(e,obs) for k,e in arms.items()}))
    raw = json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    (out/f"{item.key}-{start:02}.json.gz").write_bytes(gzip.compress(raw,mtime=0))


def collect(split,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(split,i,j,out) for i in range(len(DIMS[split])) for j in range(0,len(SEEDS[split]),2)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def load(folder):
    return [r for f in sorted(folder.glob("*.json.gz")) for r in json.loads(gzip.decompress(f.read_bytes()))]


def validate(rows,split):
    wanted = {(f"{split}_{i}",s):dims for i,dims in enumerate(DIMS[split]) for s in SEEDS[split]}
    if len(rows)!=len(wanted) or {(r["input"]["identity"],r["input"]["seed"]) for r in rows}!=set(wanted):
        raise ValueError("incomplete or duplicate fixture")
    for row in rows:
        o = row["input"]
        if tuple(o["dimensions_mm"])!=wanted[o["identity"],o["seed"]] or set(row["arms"])!=set(ARMS):
            raise ValueError("fixture mismatch")
        for arm,a in row["arms"].items():
            runs = a["runs"]
            if a["status"]!="admitted":
                if runs or a["status"] not in ("no_candidate","overlap_reject","geometry_reject","ik_reject"):
                    raise ValueError("invalid rejection")
                continue
            if tuple(r["grip"] for r in runs)!=GRIPS or len({r["initial"] for r in runs})!=1:
                raise ValueError("unpaired grip trials")
            for run in runs:
                r = run["result"]
                placed = pick.support.placement(r["settle"],r["release"]["released"])
                if placed!=r["placement"] or r["success"]!=bool(placed and r["lift"] and not r["collision"]):
                    raise ValueError("incorrect score")
                for phase in ("close","lift"):
                    samples = run["windows"][phase]
                    if len(samples)!=WINDOW:
                        raise ValueError("incomplete window")
                    for x in samples:
                        if x["ctrl"]!=[-run["grip"]]*(1 if arm=="panda" else 2):
                            raise ValueError("wrong grip command")
                        v = np.asarray([x[k] for k in FIELDS])
                        if v.shape!=(4,2) or not np.isfinite(v).all() or np.any(v[1:] < -1e-9):
                            raise ValueError("invalid force")
                        if np.any(v[2]+v[3]>v[1]+1e-8):
                            raise ValueError("projection exceeds normal force")


def quartiles(values):
    return np.quantile(values,[.25,.5,.75],axis=0).tolist() if values else None


def mean_pad(samples):
    return np.mean([x["inward"] for x in samples],axis=0)


def shared_interval(pairs):
    valid = [pair for pair in pairs if np.min(pair)>.01]
    if not valid:
        return dict(n=0,interval=None)
    averages = np.mean(valid,axis=2)
    q = np.quantile(averages,[.25,.75],axis=0)
    lo,hi = float(max(q[0])),float(min(q[1]))
    return dict(n=len(valid),interval=[lo,hi] if lo<=hi else None)


def window_stats(windows):
    return dict(
        quartiles={k:quartiles([np.mean([x[k] for x in w],axis=0) for w in windows]) for k in FIELDS},
        bilateral=sum(bool(np.min(mean_pad(w))>.01) for w in windows),
        no_contact=sum(max(max(x["normal"]) for x in w)<=.01 for w in windows),
        nonpad=sum(any(max(x["nonpad"])>.01 for x in w) for w in windows),
        saturated=sum(any(x["saturated"] for x in w) for w in windows))


def describe(rows):
    out = {}
    for j,g in enumerate(GRIPS):
        group = {}
        for arm in ARMS:
            runs = [c["arms"][arm]["runs"][j] for c in rows if c["arms"][arm]["runs"]]
            results = [x["result"] for x in runs]
            group[arm] = dict(n=len(rows),rejected=len(rows)-len(runs),
                strict=sum(r["success"] for r in results),lifted=sum(r["lift"] for r in results),
                collision=sum(r["collision"] for r in results),
                release_failure=sum(not r["release"]["released"] for r in results),
                high_load=sum(r["peak_finger_N"]>2 for r in results),
                **{p:window_stats([r["windows"][p] for r in runs]) for p in ("close","lift")})
        group["shared"] = {}
        for phase in ("close","lift"):
            pairs = [[mean_pad(c["arms"][a]["runs"][j]["windows"][phase]) for a in ARMS]
                     for c in rows if all(c["arms"][a]["runs"] for a in ARMS)]
            group["shared"][phase] = shared_interval(pairs)
        out[str(g)] = group
    return out


def paired(rows,arm,j):
    counts = {k:dict(new=0,removed=0) for k in ("strict","collision","release_failure","high_load")}
    for c in rows:
        runs = c["arms"][arm]["runs"]
        if not runs:
            continue
        def flags(r):
            return dict(strict=r["success"],collision=r["collision"],
                        release_failure=not r["release"]["released"],high_load=r["peak_finger_N"]>2)
        old,new = flags(runs[1]["result"]),flags(runs[j]["result"])
        for k in counts:
            counts[k]["new"] += int(new[k] and not old[k])
            counts[k]["removed"] += int(old[k] and not new[k])
    return counts


def summarize(rows,split):
    validate(rows,split)
    return dict(split=split,totals=describe(rows),
        paired_vs_046={arm:{str(g):paired(rows,arm,j) for j,g in enumerate(GRIPS) if j!=1} for arm in ARMS},
        by_identity={k:describe([r for r in rows if r["input"]["identity"]==k])
                     for k in sorted({r["input"]["identity"] for r in rows})},
        by_seed={str(s):describe([r for r in rows if r["input"]["seed"]==s]) for s in SEEDS[split]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=SEEDS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.read:
        collect(args.split,args.out,args.workers)
    report = summarize(load(args.read or args.out),args.split)
    (args.out/"summary.json").write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n",
                                        encoding="utf8",newline="\n")


if __name__=="__main__":
    main()
