"""Paired causal event audit, no policy changes."""
import argparse
from pathlib import Path
import numpy as np
from robot_grasp.so101 import withdrawal_timeout_recovery as r

def audit(rows):
    cases=[];by_seed={}
    for row in rows:
        r.verify(row)
        if not row["runs"]:continue
        a,b=row["runs"];z=b["recovery"];w=b["withdrawal"];i=b["intervention"]
        by_seed.setdefault(row["args"][-2],[]).append([int(r.v.safe(b))-int(r.v.safe(a)),int(b["collision"])-int(a["collision"]),int(b["success"])-int(a["success"])])
        if z["stop"] is None:continue
        src=z["plan"]["packets"] if z["plan"] else []
        p=dict(args=row["args"],first_command=w["first_command"]["step"],first_motion=w["actual_start"],
               timeout=z["stop"],second_attempt=z["attempt"],second_command=z["command"]["step"] if z["command"] else None,
               second_motion=z["actual_start"],second_finish=z["finish"],second_stop=z["second_stop"],
               sources=[v["source"] for v in src],arrivals=[v["arrival"] for v in src],
               status=z["status"],safe=[r.v.safe(x) for x in (a,b)],collision=[x["collision"] for x in (a,b)],
               high=[x["peak"]>2 for x in (a,b)],released=[x["released"] for x in (a,b)],
               separation_mm=[1000*x["gap"] for x in (a,b)],original_goal_m=(np.asarray(w["plan"]["start_tcp_m"])+[0,0,w["plan"]["geometry"]["height_m"]]).tolist(),
               first_abort_step=i["abort"]["step"])
        if src:
            assert min(p["sources"])>p["timeout"] and max(p["arrivals"])<p["second_attempt"]
        if p["second_command"] is not None:
            p["reobserve_to_command_ms"]=2*(p["second_command"]-p["timeout"])
            p["command_to_measured_motion_ms"]=None if p["second_motion"] is None else 2*(p["second_motion"]-p["second_command"])
            p["remaining_budget_ms"]=2*z["plan"]["geometry"]["budget"]
            p["segment_duration_ms"]=2*z["plan"]["geometry"]["steps"]
            p["second_min_desk_mm"]=1000*z["min_desk_m"]
            p["second_min_object_mm"]=1000*z["min_object_m"]
        cases.append(p)
    rng=np.random.default_rng(62723)
    means=np.array([np.mean(v,axis=0) for v in by_seed.values()])
    draws=means[rng.integers(0,len(means),(10000,len(means)))].mean(axis=1)
    return dict(cases=cases,seed_blocks=len(means),paired_delta_95=dict(zip(("safe","collision","strict"),np.quantile(draws,[.025,.975],axis=0).T.tolist())))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    r.f.live.m.write(a.out,{s:audit(r.load(a.root/s,s)) for s in ("dev","holdout")})

if __name__=="__main__":main()
