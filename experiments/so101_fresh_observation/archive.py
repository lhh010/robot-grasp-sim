"""Archive raw paired rows; verify capture freshness, decisions and exact summaries."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from robot_grasp.so101 import fresh_observation as r
ROOT=Path(__file__).parent

def encode(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def read(split):return [a for f in sorted(ROOT.glob(f"{split}-*.json.gz")) for a in json.loads(gzip.decompress(f.read_bytes()))]

def analysis(rows,split):
    result=r.summary(rows,split)
    timing={};fresh_complete=0;identical=0
    for row in rows:
        assert row["lanes"]["clean"]==row["lanes"]["reference"]
        for name,a in row["audits"].items():
            assert a["initial_state"]==a["final_state"] and a["observation_steps"]==0
            assert a["fixture_initializations"]==1
            assert a["redundant_resets_skipped"]==len(a["attempts"])
            assert all(t["state"]==a["initial_state"] for t in a["attempts"])
            if not a["authorized"]:assert a["total_arm_steps"]==0
            if len(a["attempts"])==2:
                first,last=([r.Frame(**f) for f in t["frames"]] for t in a["attempts"])
                if len(last)==4:
                    assert r.valid_frames(last,first);fresh_complete+=1
                    identical+=all(b.depth_sha==c.depth_sha and b.world_sha==c.world_sha for b,c in zip(first,last))
                if a["authorized"]:assert len(last)==4
            assert len(a["attempts"])<=2
    for mode in r.MODES:
        x=[row["audits"][mode] for row in rows]
        t=[a["elapsed_ns"]/1e6 for a in x]
        retry=[a["attempts"][1]["elapsed_ns"]/1e6 for a in x if len(a["attempts"])==2]
        timing[mode]=dict(total_median_ms=float(np.median(t)),total_range_ms=[min(t),max(t)],
                          retry_median_ms=float(np.median(retry)) if retry else None,
                          retry_n=len(retry))
    result.update(wall_timing=timing,fresh_complete_pairs=fresh_complete,identical_fresh_pairs=identical)
    if split=="holdout":
        z=np.array([[int(a["lanes"]["retry"]["lanes"]["extension"]["strict_body_clean"])-int(a["lanes"]["stop"]["lanes"]["extension"]["strict_body_clean"])
             for a in rows if a["seed"]==s] for s in r.SEEDS[split]])
        assert z.shape==(12,5)
        boot=np.random.default_rng(5790100).integers(0,len(z),(10000,len(z)))
        result["paired_pp_vs_stop"]=float(100*z.mean());result["seed_bootstrap_pp"]=(100*np.quantile(z[boot].mean(axis=(1,2)),[.025,.975])).tolist()
    return result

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
    print(json.dumps(final["overall"],sort_keys=True),"observation",json.dumps(final["observations"],sort_keys=True),"admit",final["admit"])
if __name__=="__main__":main()
