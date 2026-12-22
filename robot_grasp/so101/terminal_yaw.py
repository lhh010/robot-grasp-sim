"""R4a terminal-first test of a bounded yaw extension; no default change."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.so101 import box_geometry_swap as old

gap, wrist, vision, depth, base = old.gap, old.wrist, old.vision, old.depth, old.base
YAW = (-15., 15., -20., 20., -25., 25.)
SEEDS = {"diagnostic": (5710100, 5710101), "dev": range(5721000, 5721002),
         "holdout": range(5720100, 5720112)}
W = .064
LANES = ("baseline", "extension", "diagnostic")


def cases(split):
    return tuple(c for c in old.CASES if split != "diagnostic" or c.name == "left_near_square")


class Check:
    def __init__(self, env):
        self.e = env
        self.d = mj.MjData(env.m)
        self.d.qpos[:] = env.d.qpos
        self.d.mocap_pos[:] = env.d.mocap_pos
        self.d.mocap_quat[:] = env.d.mocap_quat
        self.pairs = wrist.oracle_pairs(env)
        arm = sorted({b for a,b in self.pairs})
        self.cup = [(a,b) for a in sorted(env.parts) for b in arm if gap.pair_matches(env.m,a,b)]
        self.signs = np.asarray(env.config.signs)

    def position(self, q, width):
        self.d.qpos[:self.e.arm.n] = q
        self.d.qpos[self.e.arm.jaws] = self.signs*width/2
        mj.mj_kinematics(self.e.m,self.d)

    def minimum(self, pairs, step):
        m = self.e.m
        v,a,b = min((mj.mj_geomDistance(m,self.d,a,b,wrist.DISTANCE_CAP_M,None),a,b) for a,b in pairs)
        return [1000*v, int(step), m.body(int(m.geom_bodyid[b])).name, int(a), int(b)]

    def end(self, path):
        q = dict(path)["close"][-1]
        out = {}
        for width in wrist.GAPS_M:
            self.position(q,width)
            out[str(round(width*1000))] = self.minimum(self.pairs,0)
        return {"q":q.tolist(),"widths":out, "minimum":min(x[0] for x in out.values())}

    def sweep(self,path):
        out = {}
        for phase, p in path:
            if phase not in ("approach","lower"):
                continue
            vals = {}
            for i,q in enumerate(p):
                self.position(q,W)
                for name,pairs in (("box",self.pairs),("cup",self.cup)):
                    sample = self.minimum(pairs,i)
                    if name not in vals or sample[0]<vals[name][0]:
                        vals[name] = sample
            out[phase] = vals
        out["lower_end"] = {"box":self.minimum(self.pairs,len(dict(path)["lower"])-1)}
        return out

    def later(self, path):
        out={}
        for phase,p in path:
            if phase in ("approach","lower","close"):
                continue
            for i in sorted(set(range(0,len(p),10))|{len(p)-1}):
                for width in (.036,.040,.048,.056,.064):
                    self.position(p[i],width)
                    r = self.minimum(self.pairs,i)+[width]
                    if phase not in out or r[0]<out[phase][0]:
                        out[phase]=r
        return out


def mini(row, key):
    return min(row["sweep"][phase][key][0] for phase in ("approach","lower"))


def terminal_pass(row):
    return row.get("terminal",{}).get("minimum",-np.inf)>=wrist.MIN_MM


def eligible(row, extra=False):
    return (terminal_pass(row) and "sweep" in row and mini(row,"box")>=wrist.MIN_MM
            and (not extra and row["offset_mm"]==0 or mini(row,"cup")>=gap.CUP_MARGIN_MM))


def choose(rows, extra=False):
    pool = [(k, r) for k,r in rows.items() if eligible(r,extra)]
    return sorted(pool,key=lambda kv:(kv[1]["offset_mm"],abs(kv[1]["yaw_deg"]),
            -min(kv[1]["terminal"]["minimum"],mini(kv[1],"box")),kv[1]["yaw_deg"]))


def plan(probe, estimate, box, action, angles, full=False):
    probe.action = old.offset.decode(action)
    rows,paths={},{}
    checker=Check(probe)
    for mm in old.OFFSETS:
        shift = (0.,0.) if not mm else old.offset.away(estimate,box,mm)
        for yaw in angles:
            key=f"{mm:g},{yaw:g}"
            row=rows[key]=dict(offset_mm=mm,yaw_deg=yaw,shift_m=shift)
            probe.wrist_deg=yaw
            try:
                path=tuple(old.Trial.plan(probe,pick_shift=shift))
            except ValueError as ex:
                if not str(ex).startswith("IK at"): raise
                row["ik"]=str(ex)
                continue
            if any(np.any(q<probe.arm.lo-1e-8) or np.any(q>probe.arm.hi+1e-8) for _,q in path):
                row["ik"]="joint limit"
                continue
            for _,q in path: q.flags.writeable=False
            paths[key]=path
            row.update(path=old.digest(path),terminal=checker.end(path))
            if full or terminal_pass(row):
                row["sweep"]=checker.sweep(path)
    return rows,paths


def lane(env,c,s,est,action,name,key,rows,paths):
    if key is None: return old.no_run(name,"no admissible route")
    r=rows.get(key,dict(yaw_deg=0.,offset_mm=0.,path=None))
    out=old.offset.run_lane(env,c,s,est,action,name,W,r["yaw_deg"],paths.get(key),r["offset_mm"])
    return dict(out,candidate=key,path=r["path"],seconds=float(env.d.time),
                damage=bool(env.damaged),last_phase=env.phase)


def job(item,weights,split):
    c,s=item
    with patch.object(vision.prior.bench,"Trial",gap.ApproachTrial):
        env=vision.make_scene(c.scene)
    with mj.Renderer(env.m,vision.PIXELS,vision.PIXELS) as rend:
        est,why,_,fit=depth.observe_pose_and_box(env,rend,c,s)
    vision.set_fixture(env,c.scene,s)
    row=dict(case=c.name,seed=s,start=list(env.start),yaw=env.yaw,initial_gap_mm=env.initial_gap_mm())
    if est is None or (row["initial_gap_mm"] is not None and row["initial_gap_mm"]<0):
        return dict(row,status="abstain",why=why,lanes={n:old.no_run(n,"perception or initial") for n in LANES})
    status,box=fit
    action=base.infer(base.context(base.TARGET,"mug",(est.x_m,est.y_m),est.yaw_deg),weights,"adapt_15")
    row.update(status=status,estimate=asdict(est),action=action.tolist())
    rows,paths={},{}
    baseline=extension="0,0" if status=="empty" else None
    reason="original" if baseline else "unknown"
    if status=="box":
        probe=gap.scratch_fixture(box,est)
        rows,paths=plan(probe,est,box,action,wrist.CANDIDATES,split!="holdout")
        choices=choose(rows)
        baseline=extension=choices[0][0] if choices else None
        reason="original" if baseline else "sweep_blocked" if any(map(terminal_pass,rows.values())) else "terminal_blocked"
        if reason=="terminal_blocked":
            r,p=plan(probe,est,box,action,YAW)
            rows.update(r);paths.update(p)
            checker=Check(probe)
            for key, r in choose(r,True):
                r["later"]=checker.later(paths[key])
                if all(x[0]>=wrist.MIN_MM for x in r["later"].values()):
                    extension=key
                    break
        row["box"]=asdict(box)
        # Optical decisions already frozen: true geometry is only independent scoring.
        if env.neighbor:
            truth=old.true_box(env);row["truth"]=asdict(truth)
            tp=gap.scratch_fixture(truth,est)
            assert old.pairs(tp)==old.pairs(probe)
            ck=Check(tp)
            for key,path in paths.items():
                rows[key]["true_terminal"]=ck.end(path)
                if split=="diagnostic" and abs(rows[key]["yaw_deg"])<=10:
                    rows[key]["true_sweep"]=ck.sweep(path)
                assert old.digest(path)==rows[key]["path"]
    a=lane(env,c,s,est,action,"baseline",baseline,rows,paths)
    b=dict(a,mode="extension") if baseline==extension else lane(env,c,s,est,action,"extension",extension,rows,paths)
    diag=old.no_run("diagnostic","not a historical probe")
    if split=="diagnostic" and status=="box":
        pool=[(min(r["true_terminal"]["minimum"],min(v["box"][0] for k,v in r["true_sweep"].items() if k!="lower_end")),key)
              for key,r in rows.items() if "true_sweep" in r and (not r["offset_mm"] or min(r["true_sweep"][k]["cup"][0] for k in ("approach","lower"))>=1.)]
        if pool: diag=lane(env,c,s,est,action,"diagnostic",max(pool)[1],rows,paths)
    return dict(row,reason=reason,baseline=baseline,extension=extension,candidates=rows,
                lanes=dict(baseline=a,extension=b,diagnostic=diag))


def summarize(rows,split):
    wanted={(c.name,s) for c in cases(split) for s in SEEDS[split]}
    if len(rows)!=len(wanted) or {(r["case"],r["seed"]) for r in rows}!=wanted:
        raise ValueError("incomplete cohort")
    out={}
    for r in rows:
        s=out.setdefault(r["case"],{"scenes":Counter(),"lanes":{},"terminal":{}})
        c=s["scenes"];c.update(n=1);c[r.get("reason",r["status"])]+=1
        a,b=r["lanes"]["baseline"],r["lanes"]["extension"]
        c.update(rescue=b["strict_body_clean"] and not a["strict_body_clean"],
                 regression=a["strict_body_clean"] and not b["strict_body_clean"],
                 new_choice=r.get("extension") is not None and r.get("extension")!=r.get("baseline"))
        for name,v in r["lanes"].items():
            s["lanes"].setdefault(name,Counter()).update(attempted=v["attempted"],strict=v["strict_body_clean"],
                damage=bool(v.get("damage")),collision=bool(v.get("collision")),box=bool(v.get("neighbor")),
                early=bool(v.get("early_mug_contact")),ik=v["reason"]=="IK")
        for p in r.get("candidates",{}).values():
            group="extra" if abs(p["yaw_deg"])>10 else "original"
            q=s["terminal"].setdefault(group,Counter());q.update(n=1,solved="terminal" in p,passes=terminal_pass(p),
                      true_pass=p.get("true_terminal",{}).get("minimum",-np.inf)>=1.)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--read",type=Path,nargs="+")
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.read: rows=[r for f in a.read for r in old.read(f)]
    else:
        with np.load(base.OUT/"actors.npz",allow_pickle=False) as f: fn=partial(job,weights=dict(f),split=a.split)
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(fn,[(c,s) for c in cases(a.split) for s in SEEDS[a.split]]))
        base.write_json(a.out/"rows.json",rows)
    base.write_json(a.out/"summary.json",summarize(rows,a.split))

if __name__=="__main__": main()
