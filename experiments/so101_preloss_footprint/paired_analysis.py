"""Quantify sensor contrasts and sample-relative footprint drift in same-layout pairs."""
import json
import numpy as np
from robot_grasp.so101 import preloss_footprint as p
from experiments.so101_preloss_footprint.archive import read,combined

def main():
    rows=read("holdout");report=combined(rows)
    blocks=np.array([[int(x["lanes"]["extension"]["strict_body_clean"])-int(x["lanes"]["baseline"]["strict_body_clean"])
                      for x in rows if x["seed"]==seed] for seed in p.SEEDS["holdout"]],float)
    assert blocks.shape==(12,5)
    draws=np.random.default_rng(5750100).integers(0,len(blocks),(10000,len(blocks)))
    report["paired_strict_seed_bootstrap_pp"]=(100*np.quantile(blocks[draws].mean(axis=(1,2)),[.025,.975])).tolist()
    lookup={(r["case"],r["seed"]):r for r in rows}
    for pair in report["matched"]:
        w=pair["window"]
        if w is None:continue
        row=lookup[pair["case"],pair["seed"]]
        lanes=row["lanes"]
        f,c=("extension","alternative") if pair["role"]=="extension_loses" else ("alternative","extension")
        def frames(l):
            a,b=p.packets(l);start=l["footprint"]["start"]
            return {start+5*i:(a[i],b[i]) for i in range(len(b))}
        fa,fc=frames(lanes[f]),frames(lanes[c]);lo,hi=w["ticks"]
        ticks=[t for t in sorted(fa.keys()&fc.keys()) if lo<=t<=hi and fa[t][0][-1]>>2==fc[t][0][-1]>>2]
        assert len(ticks)==w["n"]
        def drift(l):
            a,b=p.packets(l);start=l["footprint"]["start"]
            idx=[(t-start)//5 for t in ticks]
            names={4:"local_z_l_mm",5:"local_z_r_mm",10:"cup_x_mm",11:"cup_y_mm",12:"cup_z_mm"}
            out={}
            for k,n in names.items():
                initial=b[0][k]
                v=[b[i][k] for i in idx if b[i][k]!=p.MISSING]
                out[n]=None if initial==p.MISSING or len(v)<10 else float((np.median(v)-initial)*.01)
            return out
        pair["drift_from_first_10ms_sample"]=dict(failed=drift(lanes[f]),clean=drift(lanes[c]))
    print(json.dumps(report,ensure_ascii=False,separators=(",",":")))

if __name__=="__main__":main()
