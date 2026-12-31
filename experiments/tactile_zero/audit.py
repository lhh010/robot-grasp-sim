"""Offline calibration attribution and paired changes (never model inputs)."""
import argparse
import json
from pathlib import Path
import numpy as np
from robot_grasp.so101 import tactile_zero as x


def stats(values):
    return dict(n=len(values),median=float(np.median(values)) if values else None,
                p10_p90=np.quantile(values,[.1,.9]).tolist() if values else None)


def audit(rows,summary):
    actual=[r for r in rows if r.get("gate")=="admitted"]
    raw_early=[p for r in actual for p in r["trace"] if p[0]<=x.CAL_END]
    # Evaluator-only exact source baseline, not used by zeroing or admission.
    max_load=max(abs(v) for p in raw_early for v in p[4:10]) if raw_early else None
    result=dict(early_source_samples=len(raw_early),max_abs_unperturbed_early_N=max_load,
        all_early_approach=all(p[1]=="approach" for p in raw_early),streams={})
    # Post-hoc chronology for the next hypothesis only, never a gate input.
    phases={}
    for phase in ("approach","lower","close","lift"):
        groups=[[p for p in r["trace"] if p[1]==phase] for r in actual]
        groups=[g for g in groups if g]
        phases[phase]=dict(episodes=len(groups),
            samples_per_episode=[min(map(len,groups)),max(map(len,groups))],
            first_source=min(g[0][0] for g in groups),
            last_source=max(g[-1][0] for g in groups),
            max_abs_unperturbed_N=max(abs(v) for g in groups for p in g for v in p[4:10]))
    result["source_chronology"]=phases
    for s in x.STREAMS:
        q=summary["400"][s]["cases"]
        valid=[r for r in q if r["features"]["reference"]["valid"]]
        both=[r for r in q if r["features"]["raw"] is not None and r["features"]["zeroed"] is not None]
        def error(which,mass):
            return [1000*r["features"][which][14]-mass for r in both if r["args"][5]==mass]
        by_mass={str(m):{k:stats(error(k,m)) for k in ("raw","zeroed")} for m in x.MASSES}
        bad=[];transitions={}
        for m in x.MASSES:
            r=[r for r in q if r["args"][5]==m]
            a,b=zip(*[(x.decision(z,"raw_upper",{}),x.decision(z,"zeroed_upper",{})) for z in r])
            transitions[str(m)]=dict(raw_accept=sum(v is True for v in a),zero_accept=sum(v is True for v in b),
                added=sum(v is not True and w is True for v,w in zip(a,b)),
                removed=sum(v is True and w is not True for v,w in zip(a,b)))
            if m==155:
                bad=[dict(args=z["args"],ref=z["features"]["reference"],
                    raw_upper=z["features"]["raw_upper"],zeroed_upper=z["features"]["zeroed_upper"])
                    for z,v in zip(r,b) if v is True]
        result["streams"][s]=dict(valid=len(valid),common=len(both),
            reference_total_bias_N=stats([sum(r["features"]["reference"]["total_bias"]) for r in valid]),
            reference_uncertainty_N=stats([r["features"]["reference"]["support_SE_N"] for r in valid]),
            apparent_mass_error_g=by_mass,transition=transitions,primary_heavy_errors=bad)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=x.ROOT)
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    result={}
    for split in ("dev","holdout"):
        path=a.root/split/"summary.json"
        if path.exists():result[split]=audit(x.load(split,a.root),json.loads(path.read_bytes()))
    dest=a.root/"audit.json"
    if a.write:x.dump(dest,result)
    else:assert result==json.loads(dest.read_bytes())
    print("audit splits",list(result))

if __name__=="__main__":main()
