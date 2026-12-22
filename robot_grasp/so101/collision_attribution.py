"""Read-only R4a collision chronology using the frozen terminal-yaw planner."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from robot_grasp.so101 import terminal_yaw as yaw

Original = yaw.gap.ApproachTrial
FORCE_N = .01
SEEDS = {"replay": (5720100,5720101), "dev": (5731000,5731001),
         "holdout": tuple(range(5730100,5730112))}


def legacy_pair(m, parts, fingers, a, b):
    """Match Trial.measure exactly, including inactive contacts."""
    if b in parts:
        a,b=b,a
    if a not in parts:
        return m.body_weldid[m.geom_bodyid[a]] != m.body_weldid[m.geom_bodyid[b]]
    body=m.geom_bodyid[b]
    return body not in fingers and body != 0


def streams(points):
    return {"raw": points, "active": [p for p in points if p["efc"]>=0],
            "loaded": [p for p in points if p["normal_N"] is not None and p["normal_N"]>FORCE_N]}


class TraceTrial(Original):
    def reset(self,*args,**kwargs):
        super().reset(*args,**kwargs)
        self.first_events={}
        self.by_pair={}
        self.first_damage=None
        self.tick=0
        self.step_state=None

    def run(self,*args,**kwargs):
        step=self.arm.step
        def recorded(q,qd,effort):
            self.step_state=dict(pre_s=float(self.d.time),pre_q=self.d.qpos[:self.arm.n].tolist(),
                pre_gap_m=self.arm.opening(),command_q=q.tolist(),command_qd=qd.tolist(),effort=float(effort))
            return step(q,qd,effort)
        with patch.object(self.arm,"step",recorded):
            yield from super().run(*args,**kwargs)

    def sample_state(self):
        return dict(tick=self.tick,phase=self.phase,post_s=float(self.d.time),
            post_q=self.d.qpos[:self.arm.n].tolist(),post_gap_m=self.arm.opening(),
            ctrl=self.d.ctrl.tolist(),step=self.step_state)

    def measure(self):
        before=bool(self.collision)
        self.tick+=1
        super().measure()
        m,d=self.m,self.d
        points=[]
        for j,c in enumerate(d.contact):
            a,b=map(int,c.geom)
            if not legacy_pair(m,self.parts,self.arm.fingers,a,b):
                continue
            g=sorted((a,b))
            bodies=[int(m.geom_bodyid[k]) for k in g]
            normal=None
            if c.efc_address>=0:
                w=np.empty(6)
                mj.mj_contactForce(m,d,j,w)
                normal=float(w[0])
            points.append(dict(geom=g,names=[m.geom(k).name for k in g],
                bodies=bodies,body_names=[m.body(k).name for k in bodies],
                welds=[int(m.body_weldid[k]) for k in bodies],
                box=any(k in self.neighbor for k in g),cup=any(k in self.parts for k in g),
                distance_mm=float(1000*c.dist),efc=int(c.efc_address),normal_N=normal))
        if bool(self.collision) != (before or bool(points)):
            raise RuntimeError("legacy predicate mismatch")
        state=None
        if points:
            state=self.sample_state()
        for stream,items in streams(points).items():
            if not items:
                continue
            if stream not in self.first_events:
                self.first_events[stream]=dict(state,points=items)
            # Summarize distinct contact pairs per phase, not independent manifold samples.
            groups={}
            for p in items:
                groups.setdefault(tuple(p["geom"]),[]).append(p)
            for g,ps in groups.items():
                key=f"{stream}:{self.phase}:{g[0]}:{g[1]}"
                if key not in self.by_pair:
                    self.by_pair[key]=dict(stream=stream,phase=self.phase,first=dict(state,points=ps),
                                           ticks=0,peak_N=None)
                row=self.by_pair[key]
                row["ticks"]+=1
                forces=[p["normal_N"] for p in ps if p["normal_N"] is not None]
                if forces:
                    row["peak_N"]=max(forces+[row["peak_N"] or 0.])
        if self.damaged and self.first_damage is None:
            self.first_damage=dict(self.sample_state(),finger_N=self.force.tolist(),
                                   peak_N=float(self.load),compression_mm=float(self.mm))


def traced_lane(env,*args,**kwargs):
    r=PLAIN_LANE(env,*args,**kwargs)
    if r["attempted"]:
        r["trace"]=dict(first=env.first_events,pairs=env.by_pair,damage=env.first_damage,ticks=env.tick)
        assert bool(r["collision"])==("raw" in env.first_events)
    return r


PLAIN_LANE=yaw.lane


def compact(row):
    return {k:v for k,v in row.items() if k!="candidates"}


def run_one(item,weights,split):
    mode="holdout" if split in ("replay","holdout") else "dev"
    if split=="replay":
        plain=yaw.job(item,weights,mode)
    with patch.object(yaw.gap,"ApproachTrial",TraceTrial),patch.object(yaw,"lane",traced_lane):
        full=yaw.job(item,weights,mode)
    result=compact(full)
    if split=="replay":
        stripped=dict(full,lanes={k:{n:v for n,v in lane.items() if n!="trace"}
                                  for k,lane in full["lanes"].items()})
        if stripped!=plain:
            raise RuntimeError("observer perturbs selected routes, candidate digests or scores")
        result["plain_exact"]=True
    return result


def summarize(rows,split):
    cases=[c for c in yaw.old.CASES if split!="replay" or c.name=="left_near_square"]
    wanted={(c.name,s) for c in cases for s in SEEDS[split]}
    if len(rows)!=len(wanted) or {(r["case"],r["seed"]) for r in rows}!=wanted:
        raise ValueError("incomplete cohort")
    out={}
    for r in rows:
        rec=out.setdefault(r["case"],{"paired":Counter(),"baseline":Counter(),"extension":Counter(),
                                      "new_routes":Counter(),"new_first_loaded":Counter(),"new_first_raw":Counter(),
                                      "new_loaded_pairs":Counter()})
        a,b=(r["lanes"][k] for k in ("baseline","extension"))
        fresh=r.get("extension") is not None and r.get("baseline")!=r.get("extension")
        rec["paired"].update(n=1,rescue=b["strict_body_clean"] and not a["strict_body_clean"],
                             regression=a["strict_body_clean"] and not b["strict_body_clean"],new_route=fresh)
        for name,lane in (("baseline",a),("extension",b)):
            cnt=rec[name]; first=lane.get("trace",{}).get("first",{})
            cnt.update(attempted=lane["attempted"],strict=lane["strict_body_clean"],
                       collision=bool(lane.get("collision")),damage=bool(lane.get("damage")),
                       raw="raw" in first,active="active" in first,loaded="loaded" in first,
                       raw_only="raw" in first and "active" not in first)
            if name=="extension" and fresh:
                cnt=rec["new_routes"]
                cnt.update(attempted=lane["attempted"],strict=lane["strict_body_clean"],
                           collision=bool(lane.get("collision")),damage=bool(lane.get("damage")),
                           active="active" in first,loaded="loaded" in first,
                           raw_only="raw" in first and "active" not in first)
                for stream in ("raw","loaded"):
                    f=first.get(stream)
                    if f:
                        for pair in sorted({":".join(p["body_names"]) for p in f["points"]}):
                            rec["new_first_"+stream][f["phase"]+":"+pair]+=1
                pairs=[v for v in lane.get("trace",{}).get("pairs",{}).values() if v["stream"]=="loaded"]
                for pair in sorted({":".join(p["body_names"]) for v in pairs for p in v["first"]["points"]}):
                    rec["new_loaded_pairs"][pair]+=1
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--read",type=Path,nargs="+")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.read:
        rows=[r for f in a.read for r in yaw.old.read(f)]
    else:
        with np.load(yaw.base.OUT/"actors.npz",allow_pickle=False) as f:
            fn=partial(run_one,weights=dict(f),split=a.split)
        cases=[c for c in yaw.old.CASES if a.split!="replay" or c.name=="left_near_square"]
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(fn,[(c,s) for s in SEEDS[a.split] for c in cases]))
        yaw.base.write_json(a.out/"rows.json",rows)
    yaw.base.write_json(a.out/"summary.json",summarize(rows,a.split))

if __name__=="__main__": main()
