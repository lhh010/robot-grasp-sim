"""Offline bounds from already executed pairs. No online decision uses outcomes."""
import argparse
from collections import Counter
import json
from pathlib import Path

SOURCES = {"42":"grip_transfer","43":"prelift_choice","45":"arrival_window","46":"seed_consensus"}


def high(r):
    return r["peak"]>10


def strict(r):
    return r["success"] and not r["collision"] and not high(r)


def classify(x,mode):
    a,b=x["stock"],x["early"]
    risk=(b["collision"] and not a["collision"]) or (high(b) and not high(a))
    if a["success"]:
        rescue="stock_success"
    elif not b["success"]:
        rescue="both_failed"
    else:
        rescue="risk_added" if risk else "without_added_risk"
    label=("neither","early_only","stock_only","both")[2*int(strict(a))+int(strict(b))]
    if label=="neither":
        label="both_failed" if rescue=="both_failed" else "unsafe_success"
    if mode not in (None,"early","stock"):
        raise ValueError("unknown choice")
    return dict(args=x["args"],rescue=rescue,strict=label,choice=mode,
                missed=mode=="stock" and rescue=="without_added_risk",
                chosen_risk=mode=="early" and risk)


def choice(version,x):
    if version=="42":
        return None
    if version=="43":
        return x["choice"]
    if version=="45":
        return x["windows"]["arrival40"]["mode"]
    return x["decisions"]["arrival40"]["full"]


def report(rows):
    return dict(n=len(rows),rescue=Counter(x["rescue"] for x in rows),
                strict=Counter(x["strict"] for x in rows),
                missed=sum(x["missed"] for x in rows) if any(x["choice"] for x in rows) else None,
                chosen_risk=sum(x["chosen_risk"] for x in rows) if any(x["choice"] for x in rows) else None)


def audit():
    seen=set()
    out={}
    for version,folder in SOURCES.items():
        root=Path("experiments")/folder/"holdout"
        cases=json.loads((root/"summary.json").read_bytes())["cases"]
        keys={tuple(x["args"]) for x in cases}
        seeds={x[4] for x in keys}
        if len(cases)!=len(keys) or seeds & seen:
            raise ValueError("duplicate context or reused seed")
        seen.update(seeds)
        rows=[classify(x,choice(version,x)) for x in cases if "early" in x and "stock" in x]
        groups={f"{s}_{m}":report([x for x in rows if x["args"][1]==s and x["args"][-1]==m])
                for s,m in sorted({(x["args"][1],x["args"][-1]) for x in rows})}
        out[version]=dict(initial=len(cases),total=report(rows),groups=groups,cases=rows)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    (opt.out/"summary.json").write_text(json.dumps(audit(),indent=2,sort_keys=True)+"\n",
                                        encoding="utf8",newline="\n")
