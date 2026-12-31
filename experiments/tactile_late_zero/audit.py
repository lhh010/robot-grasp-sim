"""Evaluator-only reference freshness and matched conservative transitions."""
import argparse
import json
from pathlib import Path
import numpy as np
from robot_grasp.so101 import tactile_late_zero as x


def stat(v):
    return dict(n=len(v),median=float(np.median(v)) if v else None,
                p10_p90=np.quantile(v,[.1,.9]).tolist() if v else None)


def audit(rows,summary):
    actual=[r for r in rows if r.get("gate")=="admitted"]
    phases={}
    for phase in ("approach","lower","close","lift"):
        p=[v for row in actual for v in row["trace"] if v[1]==phase]
        phases[phase]=dict(n=len(p),max_abs_source_N=max((abs(s) for r in p for s in r[4:10]),default=None))
    result=dict(source_phases=phases,streams={})
    for stream in x.STREAMS:
        p=summary["400"][stream]["cases"];r={}
        for k in ("early","wide","late"):
            valid=[v["reference"][k] for v in p if v["reference"].get(k,{}).get("valid")]
            r[k]=dict(count=len(valid),packets=stat([v["n"] for v in valid]),
                      age_last_ms=stat([v["last_age_ms"] for v in valid]),
                      age_median_ms=stat([v["median_age_ms"] for v in valid]),
                      se_N=stat([v["se_N"] for v in valid]))
        pair=[v for v in p if all(v["scores"][k] is not None for k in ("early","late"))]
        changes={}
        for k in x.RULES:
            trans={}
            for m in x.MASSES:
                q=[v for v in p if v["args"][5]==m]
                a,b=zip(*[(x.measured_light(v,"raw","upper"),x.measured_light(v,k,"upper")) for v in q])
                trans[str(m)]=dict(raw=sum(v is True for v in a),candidate=sum(v is True for v in b),
                                   added=sum(v is not True and w is True for v,w in zip(a,b)),
                                   removed=sum(v is True and w is not True for v,w in zip(a,b)))
            changes[k]=dict(transitions=trans,allowance_g=stat([1000*v["scores"][k]["allowance"] for v in p if v["scores"][k]]),
                error_g={str(m):stat([1000*v["scores"][k]["median"]-m for v in pair if v["args"][5]==m and v["scores"][k]]) for m in x.MASSES},
                heavy_errors=[dict(args=v["args"],score=v["scores"][k],references=v["reference"])
                    for v in p if v["args"][5]==155 and x.measured_light(v,k,"upper") is True])
        result["streams"][stream]=dict(references=r,common_early_late=len(pair),changes=changes)
    return result


def main():
    a=argparse.ArgumentParser();a.add_argument("--root",type=Path,default=x.ROOT);a.add_argument("--write",action="store_true");o=a.parse_args()
    result={}
    for split in x.SEEDS:
        p=o.root/split/"summary.json"
        if p.exists():result[split]=audit(x.load(split,o.root),json.loads(p.read_bytes()))
    f=o.root/"audit.json"
    if o.write:x.dump(f,result)
    else:assert result==json.loads(f.read_bytes())
    print("audit",list(result))

if __name__=="__main__":main()
