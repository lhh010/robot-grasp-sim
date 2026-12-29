"""Offline normal/tangential decomposition of signed slide-contact force."""
import argparse
from collections import Counter
import json
import lzma
from pathlib import Path

import numpy as np
from robot_grasp.so101 import jaw_constraint_audit as a

def decomposition(sample):
    """Contact frame rows are world basis; geom0 gets minus, geom1 plus wrench.
    Slides have no angular DOF contribution. Validate against exact J^T f for
    EACH contact, not inferred from the magnitude of scalar normal load.
    """
    axes=np.asarray(sample["axes_world"])
    groups={k:np.zeros((2,2)) for k in a.GROUPS[:4]}
    error=0.
    for p in sample["contacts"]:
        if p["group"] not in groups:continue
        frame=np.asarray(p["frame"]);wrench=np.asarray(p["wrench_local"])
        normal=frame[0]*wrench[0]
        tangent=frame[1:3].T@wrench[1:3]
        sign=np.array([int(p["bodies"][1]==j)-int(p["bodies"][0]==j) for j in ("jaw_l","jaw_r")])
        z=np.stack([sign*(axes@normal),sign*(axes@tangent)])
        err=float(np.max(np.abs(z.sum(axis=0)-p["jaw_N"])))
        if err>a.TOL: raise ValueError(f"contact-frame projection differs from J^T f: {err}")
        error=max(error,err)
        groups[p["group"]]+=z
    return dict(groups={k:dict(normal_N=x[0].tolist(),tangent_N=x[1].tolist()) for k,x in groups.items()},error=error)

def opposing_component(z):
    n=np.asarray(z["normal_N"]);t=np.asarray(z["tangent_N"])
    # Count strictly negative tangential projection, greater opposing magnitude
    # than normal; 0.01N avoids floating noise in the classification only.
    return (t<-.01)&(-t>np.maximum(0.,-n))

def summarize(rows):
    groups={};cases=[];maxerr=0.;total_samples=0
    for row in rows:
        if not row["runs"]: continue
        r=row["runs"][1];z=r["constraint_audit"];abort=r["intervention"]["abort"] is not None
        key=("abort" if abort else "no_abort")+("_released" if r["released"] else "_unreleased")
        counts=groups.setdefault(key,Counter())
        counts["episodes"]+=1;sats=0;tangent_dominant=0;both=0;rel=None;terminal=None
        for x in z["samples"]:
            d=decomposition(x);total_samples+=1;maxerr=max(maxerr,d["error"])
            ob=d["groups"]["jaw_object"]
            if a.sat(x):
                sats+=1;t=opposing_component(ob);tangent_dominant+=int(any(t));both+=int(all(t))
            if x["step"]==z["release"]["sample_step"]: rel=ob
            if x["step"]==z["terminal"]["sample_step"]:terminal=ob
        assert rel is not None and terminal is not None
        counts["saturated_samples"]+=sats
        counts["sat_tangent_dominant_any"]+=tangent_dominant
        counts["sat_tangent_dominant_both"]+=both
        counts["episodes_with_saturation"]+=int(sats>0)
        counts["episodes_with_tangent_dominant"]+=int(tangent_dominant>0)
        counts["release_tangent_dominant_both"]+=int(all(opposing_component(rel)))
        if not r["released"] or r["withdrawal"]["status"] in ("no_eligible_window","time_budget"):
            cases.append(dict(args=row["args"],status=r["withdrawal"]["status"],group=key,
                saturated_samples=sats,sat_tangent_dominant_any=tangent_dominant,
                sat_tangent_dominant_both=both,release=rel,terminal=terminal))
    return dict(groups={k:dict(v) for k,v in groups.items()},sample_count=total_samples,
                max_contact_projection_error_N=maxerr,cases=cases)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=(*a.SIZES,"historical"),required=True)
    p.add_argument("--read",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    opt=p.parse_args()
    if opt.split=="historical":
        rows=json.loads(lzma.decompress((opt.read/"replay.json.xz").read_bytes()))
        for row in rows:a.verify(row)
    else: rows=a.load(opt.read,opt.split)
    a.f.live.m.write(opt.out,summarize(rows))

if __name__=="__main__":main()
