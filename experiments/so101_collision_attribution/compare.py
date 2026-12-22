"""Summarize paired placement and replay attribution without counting points as scenes."""
import gzip
import json
from collections import Counter
from pathlib import Path
import numpy as np
from robot_grasp.so101.collision_attribution import SEEDS

ROOT=Path(__file__).parent

def rows(split):
    return [r for s in SEEDS[split] for r in json.loads(gzip.decompress((ROOT/f"{split}-{s}.json.gz").read_bytes()))]

def paired(rows):
    blocks=[]
    for seed in SEEDS["holdout"]:
        block=[r for r in rows if r["seed"]==seed]
        assert len(block)==5
        blocks.append([int(r["lanes"]["extension"]["strict_body_clean"])-int(r["lanes"]["baseline"]["strict_body_clean"]) for r in block])
    block=np.array(blocks,float)
    indices=np.random.default_rng(5730100).integers(0,len(block),(10000,len(block)))
    ci=np.quantile(block[indices].mean(axis=(1,2)),[.025,.975])
    return dict(n=len(rows),baseline=sum(r["lanes"]["baseline"]["strict_body_clean"] for r in rows),
                extension=sum(r["lanes"]["extension"]["strict_body_clean"] for r in rows),
                rescue=int(np.sum(block==1)),regression=int(np.sum(block==-1)),
                delta_pp=float(block.mean()*100),seed_bootstrap_pp=(ci*100).tolist())

def history(rows):
    out=Counter()
    phases=Counter()
    pairs=Counter()
    all_loaded_pairs=Counter()
    for r in rows:
        if not r["historical"]["exact_lane"]:
            out["mismatch"]+=1
            continue
        out["exact"]+=1
        tr=r["lanes"]["extension"]["trace"]
        for k in ("raw","active","loaded"):
            if k in tr["first"]:out[k]+=1
        if len(tr["first"])==3 and len({v["tick"] for v in tr["first"].values()})==1:
            out["same_first_tick"]+=1
        for pair in sorted({":".join(p["body_names"]) for v in tr["pairs"].values() if v["stream"]=="loaded" for p in v["first"]["points"]}):
            all_loaded_pairs[pair]+=1
        if "loaded" in tr["first"]:
            event=tr["first"]["loaded"]
            phases[event["phase"]]+=1
            for pair in sorted({":".join(p["body_names"]) for p in event["points"]}):
                pairs[pair]+=1
        if any(p["box"] for v in tr["pairs"].values() if v["stream"]=="loaded" for p in v["first"]["points"]):
            out["loaded_box"]+=1
    return dict(n=len(rows),counts=out,first_loaded_phases=phases,first_loaded_pairs=pairs,any_loaded_pairs=all_loaded_pairs)

if __name__=="__main__":
    historical=[r for f in sorted(ROOT.glob("historical-*.json.gz")) for r in json.loads(gzip.decompress(f.read_bytes()))]
    assert len(historical)==12
    print(json.dumps(dict(holdout=paired(rows("holdout")),historical=history(historical)),indent=2))
