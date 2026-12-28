"""Recompute paired causal audit without changing the frozen detector."""
import argparse
from collections import Counter
from pathlib import Path
import json
import lzma
import numpy as np
from robot_grasp.so101 import selective_confirmation as s


def stats(values):
    return dict(n=len(values),min=min(values,default=None),
                median=float(np.median(values)) if values else None,max=max(values,default=None))


def audit(rows):
    out=Counter();cases=[];delays=[];commands={m:[] for m in s.MODES}
    responses={m:{"slow":[],"gap":[]} for m in s.MODES}
    for row in rows:
        s.verify(row)
        if not row["runs"]:continue
        a,b,d=row["runs"]
        ai,bi,di=(r["intervention"] for r in (a,b,d))
        assert ai["abort"] is None and not ai["command"]
        original=bi["alarm"]["first"]
        events=di["alarm"]["events"]
        n=di["alarm"]["first"]
        if original:
            candidate=events[0]["candidate"] if events else di["alarm"]["pending"]
            assert candidate is not None
            assert candidate=={k:v for k,v in original.items() if k!="prefix"}
            out["original_alarms"]+=1
            out["confirmed_same_step"]+=int(n is not None and n["step"]==original["step"])
            out["confirmed_later"]+=int(n is not None and n["step"]>original["step"])
            out["never_confirmed"]+=int(n is None)
            if n:delays.append(2*(n["step"]-original["step"]))
        else:
            assert not events and n is None
        for mode,r,i in zip(s.MODES,(a,b,d),(ai,bi,di)):
            if i["abort"] is not None:
                t=i["abort"]["step"]
                for k in ("arm","jaw"):
                    if k in i["command"]:
                        commands[mode].append(2*(i["command"][k]["step"]-t))
                for k in ("slow","gap"):
                    if k in i["response"]:responses[mode][k].append(2*(i["response"][k]-t))
        if (events and events[0]["resolution"]!="immediate") or (a["success"] and original):
            case=dict(args=row["args"],base_strict=a["success"],strict=[r["success"] for r in (a,b,d)],
                      collisions=[r["collision"] for r in (a,b,d)],high=[r["peak"]>2 for r in (a,b,d)],
                      released=[r["released"] for r in (a,b,d)],safe=[s.v.safe(r) for r in (a,b,d)],
                      original_alarm=original,confirmation=n,events=events,
                      no_intervention_collision=a["telemetry"]["events"].get("jaw_collision"),
                      immediate_command=bi["command"],confirm_command=di["command"],
                      immediate_response=bi["response"],confirm_response=di["response"])
            cases.append(case)
        for e in events:
            out[e["resolution"]]+=1
            out["candidate_"+e["candidate"]["phase"]]+=1
    # Block bootstrap across independent scene seeds, preserving all sizes/masses/shapes
    groups={}
    for row in rows:
        if not row["runs"]: continue
        _,b,d=row["runs"]
        groups.setdefault(row["args"][-2],[]).append((int(d["success"])-int(b["success"]),int(d["collision"])-int(b["collision"])))
    rng=np.random.default_rng(62623)
    blocks=np.array([np.mean(v,axis=0) for v in groups.values()])
    draws=np.mean(blocks[rng.integers(0,len(blocks),(10000,len(blocks)))],axis=1)
    return dict(counts=dict(out),cases=cases,alarm_delay_ms=stats(delays),
                command_delay_ms={k:stats(v) for k,v in commands.items()},
                measured_response_ms={k:{j:stats(x) for j,x in v.items()} for k,v in responses.items()},
                seed_block_delta=dict(n_seeds=len(groups),strict_95=np.quantile(draws[:,0],[.025,.975]).tolist(),
                                      collision_95=np.quantile(draws[:,1],[.025,.975]).tolist()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result={split:audit(s.load(a.root/split,split)) for split in ("dev","holdout")}
    historical=json.loads(lzma.decompress((a.root/"historical/rows.json.xz").read_bytes()))
    result["historical"]=audit(historical)
    s.f.live.m.write(a.out,result)

if __name__=="__main__":main()
