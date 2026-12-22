"""Reproduce all summaries and matched preloss sensor contrasts."""
import argparse
import gzip
import json
from pathlib import Path
from collections import Counter
import numpy as np
from robot_grasp.so101 import preloss_footprint as p

ROOT=Path(__file__).parent

def encode(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()

def read(split):
    return [r for file in sorted(ROOT.glob(f"{split}-*.json.gz")) for r in json.loads(gzip.decompress(file.read_bytes()))]

def archive(src,split):
    rows=json.loads((src/"rows.json").read_text())
    assert p.summary(rows,split)==json.loads((src/"summary.json").read_text())
    for seed in p.SEEDS[split]:
        rr=[r for r in rows if r["seed"]==seed]
        path=ROOT/f"{split}-{seed}.json.gz"
        path.write_bytes(gzip.compress(encode(rr),mtime=0))
    assert sorted(read(split),key=lambda r:(r["seed"],r["case"]))==sorted(rows,key=lambda r:(r["seed"],r["case"]))
    (ROOT/f"{split}_summary.json.gz").write_bytes(gzip.compress(encode(p.summary(rows,split)),mtime=0))

def summarize_sensor_window(fail,good,window):
    if window is None:return None
    def ticks(l):
        a,b=p.packets(l)
        return {l["footprint"]["start"]+5*i:x for i,x in enumerate(a)}
    a,b=ticks(fail),ticks(good);t0,t1=window["ticks"]
    ts=[t for t in sorted(a.keys()&b.keys()) if t0<=t<=t1 and a[t][-1]>>2==b[t][-1]>>2]
    def metrics(r):
        z=np.array([r[t] for t in ts],dtype=float)
        valid=z[:,3]!=p.shadow.INVALID
        return dict(n=len(z),load_min_N=float(np.median(np.min(z[:,:2],axis=1))*.01),
            load_difference_N=float(np.median(np.abs(z[:,0]-z[:,1]))*.01),
            gap_mm=float(np.median(z[:,2])*.05),
            valid_slip=int(valid.sum()),
            slip_m_s=float(np.median(z[valid,3])*.001) if valid.any() else None)
    return dict(failed=metrics(a),clean=metrics(b))

def combined(rows):
    score=Counter();groups={};paired=[];seed_sets={};missing=Counter()
    for row in rows:
        a,b=row["lanes"]["baseline"],row["lanes"]["extension"]
        score.update(n=1,baseline_strict=a["strict_body_clean"],extension_strict=b["strict_body_clean"],
             rescue=b["strict_body_clean"] and not a["strict_body_clean"],regression=a["strict_body_clean"] and not b["strict_body_clean"])
        for name,l in row["lanes"].items():
            if name=="diagnostic" or not l["attempted"] or (name=="baseline" and row.get("baseline")==row.get("extension")):continue
            target=p.loss_tick(l) is not None
            clean=l["strict_body_clean"] and not target
            group="target" if target else "clean" if clean else "other"
            lane_group="diagnostic_alternative" if name=="alternative" else "policy_unique"
            group_id=(lane_group,group)
            seed_sets.setdefault(group_id,set()).add(row["seed"])
            g=groups.setdefault(lane_group,{}).setdefault(group,Counter())
            g["n"]+=1
            packets,_=p.packets(l)
            if not packets:
                g["no_packets"]+=1;continue
            onset=p.loss_tick(l)
            pre=[x for i,x in enumerate(packets) if onset is None or l["footprint"]["start"]+5*i<onset]
            missing[lane_group+":"+group+":samples"]+=len(pre)
            missing[lane_group+":"+group+":invalid"]+=sum(x[3]==p.shadow.INVALID for x in pre)
            for kind in ("either","both"):
                for dt,rules in p.warnings(l,kind).items():
                    for rule,buckets in rules.items():
                        key=f"{kind}:{dt}:{rule}"
                        if p.loss_tick(l,kind) is not None:
                            hits=[x=="timely" for x in buckets]
                            g[key+":timely_any"]+=any(hits)
                            g[key+":timely_both"]+=all(hits)
                            if any(hits):seed_sets.setdefault((lane_group,key+":timely_any"),set()).add(row["seed"])
                            if all(hits):seed_sets.setdefault((lane_group,key+":timely_both"),set()).add(row["seed"])
                        elif clean:
                            alarm=any(x!="silent" for x in buckets)
                            g[key+":false_any"]+=alarm
                            if alarm:seed_sets.setdefault((lane_group,key+":false_any"),set()).add(row["seed"])
                        else:g[key+":other_alert"]+=any(x!="silent" for x in buckets)
        alt=row["lanes"].get("alternative")
        if alt and b["attempted"]:
            for fail,good,role in ((b,alt,"extension_loses"),(alt,b,"alternative_loses")):
                if good["strict_body_clean"] and p.loss_tick(fail) is not None:
                    w=p.paired_window(fail,good)
                    paired.append(dict(seed=row["seed"],case=row["case"],role=role,window=w,
                                       sensor=summarize_sensor_window(fail,good,w)))
    return dict(scores=score,groups=groups,unique={":".join(k):len(v) for k,v in seed_sets.items()},
                missing=missing,matched=paired)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("split",choices=p.SEEDS);ap.add_argument("--src",type=Path)
    a=ap.parse_args()
    if a.src:archive(a.src,a.split)
    rows=read(a.split)
    assert p.summary(rows,a.split)==json.loads(gzip.decompress((ROOT/f"{a.split}_summary.json.gz").read_bytes()))
    print(json.dumps(combined(rows),indent=2))

if __name__=="__main__":main()
