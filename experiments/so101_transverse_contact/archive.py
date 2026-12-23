"""Archive per-seed raw rows and verify exact reproducibility of summaries."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from robot_grasp.so101 import transverse_contact as t

ROOT=Path(__file__).parent

def encode(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def read(split):
    return [r for f in sorted(ROOT.glob(f"{split}-*.json.gz")) for r in json.loads(gzip.decompress(f.read_bytes()))]

def analyze(rows,split,deltas):
    result=t.summary(rows,split,deltas)
    if split=="replay":
        old_root=ROOT.parent/"so101_retention_chronology"
        for row in rows:
            old=json.loads(gzip.decompress((old_root/f"replay-{row['seed']}-0.json.gz").read_bytes()))[0]
            assert row["plain_exact"]
            for n in ("baseline","extension","diagnostic"):
                assert t.fp.compact_lane(old["lanes"][n])=={k:v for k,v in row["lanes"][n].items() if k!="contact_windows"}
        result["archived_lane_parity"]=True
    if split=="holdout":
        n=t.key(deltas[0])
        z=np.array([[int(r["lanes"][n]["strict_body_clean"])-int(r["lanes"]["extension"]["strict_body_clean"])
                     for r in rows if r["seed"]==s] for s in t.SEEDS[split]])
        assert z.shape==(12,5)
        boot=np.random.default_rng(5770100).integers(0,len(z),(10000,len(z)))
        result.update(paired_pp=float(100*z.mean()),seed_bootstrap_pp=(100*np.quantile(z[boot].mean(axis=(1,2)),[.025,.975])).tolist())
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=t.SEEDS)
    p.add_argument("--src",type=Path);p.add_argument("--chosen",choices=("minus","plus"));a=p.parse_args()
    if (a.split=="holdout")!=(a.chosen is not None):p.error("specify chosen only in holdout")
    ds=t.DELTAS if a.chosen is None else tuple(d for d in t.DELTAS if t.key(d)==a.chosen)
    if a.src:
        rr=json.loads((a.src/"rows.json").read_text())
        assert t.summary(rr,a.split,ds)==json.loads((a.src/"summary.json").read_text())
        for seed in t.SEEDS[a.split]:
            (ROOT/f"{a.split}-{seed}.json.gz").write_bytes(gzip.compress(encode([r for r in rr if r["seed"]==seed]),mtime=0))
        assert sorted(read(a.split),key=lambda r:(r["seed"],r["case"]))==sorted(rr,key=lambda r:(r["seed"],r["case"]))
        (ROOT/f"{a.split}_summary.json").write_bytes(encode(analyze(rr,a.split,ds)))
    final=analyze(read(a.split),a.split,ds)
    assert final==json.loads((ROOT/f"{a.split}_summary.json").read_text())
    print(json.dumps(final["overall"],sort_keys=True), "chosen:",final["chosen"])
if __name__=="__main__":main()
