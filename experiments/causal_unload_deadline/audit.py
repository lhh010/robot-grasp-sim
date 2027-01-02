"""Summarize per-scene worst-phase alarm lead without changing the detector."""
import json
import lzma
from pathlib import Path

ROOT=Path(__file__).resolve().parent
LEAD=20


def report(root=ROOT):
    raw=json.loads(lzma.decompress((root/"dev/summary.json.xz").read_bytes()))
    out={k:v for k,v in raw.items() if k not in ("cases","per_config")}
    deadlines=[]
    for c in raw["cases"]:
        cross=c["truth"]["cross"]
        if cross is None:
            continue
        e=dict(job=c["job"],deadline=c["deadline"],cross=cross,
               relative_cross=cross-c["onset"],optimistic_lead=cross-c["deadline"])
        for method in ("hand","learned"):
            n=sum(r[method] is True and cross-c["deadline"]>=LEAD for r in c["observations"])
            e[method]=dict(timely=n,regimes=len(c["observations"]),missed_or_late=len(c["observations"])-n,
                           worst_phase_lead_ms=cross-c["deadline"] if n==len(c["observations"]) else None,
                           max_evidence_age_ms=max((r["age"] for r in c["observations"] if r["age"] is not None),default=None))
        deadlines.append(e)
    out["per_crossing_deadline"]=deadlines
    out["timely_fraction"]={k:v["timely"]/v["crossings"] for k,v in raw["total"].items()}
    # A per-configuration worst case is not the same as aggregate average.
    out["worst_config"]={}
    for mode in ("hand","learned"):
        k,v=min(raw["per_config"].items(),key=lambda item:item[1][mode]["timely"])
        out["worst_config"][mode]=dict(config=k,metrics=v[mode])
    return out


if __name__=="__main__":
    print(json.dumps(report(),sort_keys=True,indent=2))
