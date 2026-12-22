"""Recompute exact archives, retention contrasts and seed-block uncertainty."""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
import numpy as np
from robot_grasp.so101 import pick_height as p

ROOT=Path(__file__).parent

def encode(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()

def rows(split):
    return [r for file in sorted(ROOT.glob(f"{split}-*.json.gz")) for r in json.loads(gzip.decompress(file.read_bytes()))]

def pack(src,split):
    rr=json.loads((src/"rows.json").read_text())
    assert p.summary(rr,split)==json.loads((src/"summary.json").read_text())
    for seed in p.SEEDS[split]:
        f=ROOT/f"{split}-{seed}.json.gz"
        f.write_bytes(gzip.compress(encode([r for r in rr if r["seed"]==seed]),mtime=0))
    assert sorted(rows(split),key=lambda r:(r["seed"],r["case"]))==sorted(rr,key=lambda r:(r["seed"],r["case"]))
    (ROOT/f"{split}_summary.json").write_bytes(encode(p.summary(rr,split)))

def analysis(rr,split):
    stat=p.summary(rr,split)
    changes=Counter();executed=[]
    for r in rr:
        a,b=r["lanes"]["extension"],r["lanes"]["height"];status=r["height_status"]
        changes.update(n=1,stock_strict=a["strict_body_clean"],height_strict=b["strict_body_clean"],
                    rescue=b["strict_body_clean"] and not a["strict_body_clean"],
                    regression=a["strict_body_clean"] and not b["strict_body_clean"],
                    executed=status=="executed",blocked=status=="blocked")
        if status=="executed":
            c=p.early_contact(a);d=p.early_contact(b)
            drift={k:None if c is None or d is None or c[k] is None or d[k] is None else d[k]-c[k] for k in
                    ("contact_z_l_mm","contact_z_r_mm","edge_l_mm","edge_r_mm","cup_x_mm","cup_y_mm","cup_z_mm")}
            executed.append(dict(seed=r["seed"],case=r["case"],stock_strict=a["strict_body_clean"],
                height_strict=b["strict_body_clean"],delta_contact=drift,
                stock_damage=a.get("damage_event"),height_damage=b.get("damage_event"),
                stock_chronology=a.get("chronology"),height_chronology=b.get("chronology"),
                stock_reason=a["reason"],height_reason=b["reason"],margins_mm=r["height_check"]["margins_mm"]))
    out=dict(summary=stat,changes=changes,executed=executed)
    if split=="holdout":
        z=np.array([[int(r["lanes"]["height"]["strict_body_clean"])-int(r["lanes"]["extension"]["strict_body_clean"])
             for r in rr if r["seed"]==s] for s in p.SEEDS[split]],float)
        assert z.shape==(12,5)
        boot=np.random.default_rng(5760100).integers(0,len(z),(10000,len(z)))
        out["paired_pp"]=float(100*z.mean())
        out["seed_bootstrap_pp"]=(100*np.quantile(z[boot].mean(axis=(1,2)),[.025,.975])).tolist()
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("split",choices=p.SEEDS);ap.add_argument("--src",type=Path)
    a=ap.parse_args()
    if a.src:pack(a.src,a.split)
    rr=rows(a.split)
    assert p.summary(rr,a.split)==json.loads((ROOT/f"{a.split}_summary.json").read_text())
    print(json.dumps(analysis(rr,a.split),sort_keys=True,separators=(",",":")))

if __name__=="__main__":main()
