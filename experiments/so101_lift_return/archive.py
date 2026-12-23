"""Recompute cohort and replay parity, store deterministic raw archives."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from robot_grasp.so101 import lift_return as r
ROOT=Path(__file__).parent

def encode(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def read(split):return [a for f in sorted(ROOT.glob(f"{split}-*.json.gz")) for a in json.loads(gzip.decompress(f.read_bytes()))]

def analysis(rows,split):
    out=r.summary(rows,split)
    if split=="replay":
        oldroot=ROOT.parent/"so101_transverse_contact"
        for row in rows:
            old=json.loads(gzip.decompress((oldroot/f"replay-{row['seed']}.json.gz").read_bytes()))[0]
            for n,m in (("baseline","baseline"),("extension","extension"),("diagonal","minus")):
                a={k:v for k,v in row["lanes"][n].items() if k!="return_trace"}
                if n=="diagonal":a["mode"]="minus"
                assert a==old["lanes"][m],(row["seed"],n,[k for k in a if a[k]!=old["lanes"][m].get(k)])
        out["archived_lane_parity"]=True
    if split=="holdout":
        z=np.array([[int(a["lanes"]["late"]["strict_body_clean"])-int(a["lanes"]["extension"]["strict_body_clean"])
             for a in rows if a["seed"]==s] for s in r.SEEDS[split]])
        assert z.shape==(12,5)
        boot=np.random.default_rng(5780100).integers(0,len(z),(10000,len(z)))
        out["paired_pp"]=float(100*z.mean());out["seed_bootstrap_pp"]=(100*np.quantile(z[boot].mean(axis=(1,2)),[.025,.975])).tolist()
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=r.SEEDS)
    p.add_argument("--src",type=Path);a=p.parse_args()
    if a.src:
        rows=json.loads((a.src/"rows.json").read_text())
        assert r.summary(rows,a.split)==json.loads((a.src/"summary.json").read_text())
        for seed in r.SEEDS[a.split]:
            (ROOT/f"{a.split}-{seed}.json.gz").write_bytes(gzip.compress(encode([x for x in rows if x["seed"]==seed]),mtime=0))
        assert sorted(read(a.split),key=lambda x:(x["seed"],x["case"]))==sorted(rows,key=lambda x:(x["seed"],x["case"]))
        (ROOT/f"{a.split}_summary.json").write_bytes(encode(analysis(rows,a.split)))
    final=analysis(read(a.split),a.split)
    assert final==json.loads((ROOT/f"{a.split}_summary.json").read_text())
    print(json.dumps(final["overall"],sort_keys=True),"pairs",len(final["pairs"]),"net",final["paired_net"],"admit",final["admit"])
if __name__=="__main__":main()
