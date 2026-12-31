"""Replay alpha.62 archive and audit timing; no simulation or controller changes."""
import argparse
from collections import Counter
import json
import lzma
from pathlib import Path
import statistics
from robot_grasp.so101 import tactile_stable_load as s


def median(values):
    return statistics.median(values) if values else None


def build(root):
    rows=s.load("dev",root)
    summary=s.summarize(rows)
    assert summary==json.loads(lzma.decompress((root/"dev_summary.json.xz").read_bytes()))
    selection=json.loads((root/"selection.json").read_bytes())
    assert selection==dict(gate=s.gate(summary),limit_kg=s.LIMIT,
                           primary=s.PRIMARY,primary_ms=s.PRIMARY_MS)
    assert not (root/"holdout").exists() and not selection["gate"]
    physical=[r for r in rows if r.get("gate")=="admitted"]
    phase=Counter(x[1] for r in physical for x in r["trace"])
    assert all(x[4:10]==[0.]*6 for r in physical for x in r["trace"]
               if x[1] in ("approach","lower"))
    clocks=dict(samples=sum(phase.values()),phase=dict(phase),
                close_to_lift_ms=sorted({2*(r["lift"]-r["close"]) for r in physical}),
                final_sample_after_close_ms=sorted({2*(r["trace"][-1][0]-r["close"]) for r in physical}))
    scores={}
    for time in s.TIMES:
        table=summary[str(time)]
        scores[str(time)]={}
        for stream,g in table.items():
            cases=g["cases"]
            ref=[r["reference"].get("bounded",{}) for r in cases]
            z=[r["scores"][s.PRIMARY] for r in cases if r["scores"][s.PRIMARY] is not None]
            scores[str(time)][stream]=dict(metrics=g["total"],reference_reasons=dict(Counter(
                x.get("reason","admission") for x in ref)),reference_age_ms=median([
                x["last_age_ms"] for x in ref if x.get("valid")]),
                stable_packets_median=median([r["n_stable"] for r in cases]),
                remaining_ms=sorted({r["remaining_ms"] for r in cases if "remaining_ms" in r}),
                last_arrival_slack_ms=median([2*(r["deadline"]+1-r["latest_arrival"]) for r in cases
                         if r["latest_arrival"] is not None]),
                median_uncertainty_g=median([1000*x["uncertainty"] for x in z]),
                median_reference_allowance_g=median([1000*x["reference_allowance"] for x in z]))
    return dict(physical=summary["physical"],clocks=clocks,matched_surface_pairs=len(rows)//2,
                scores=scores,selection=selection)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=s.ROOT)
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    audit=build(args.root)
    path=args.root/"audit.json"
    if args.write:s.dump(path,audit)
    else:assert json.loads(path.read_bytes())==audit
    print("archive exact replay",audit["physical"],audit["selection"])
