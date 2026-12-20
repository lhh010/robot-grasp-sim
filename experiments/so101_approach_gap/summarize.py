"""Summarize paired approach-gap results, counting unknown and no-route as failures."""
import argparse
from collections import Counter
import json
from pathlib import Path


def summary(rows):
    totals={}
    for name in ("all",*dict.fromkeys(r["case"] for r in rows)):
        rs=[r for r in rows if name=="all" or r["case"]==name]
        valid=[r for r in rs if r["status"]!="invalid"]
        paired=[r for r in valid if r["status"]=="evaluated"]
        out=dict(valid=len(valid),total=len(rs),cup_abstentions=len(valid)-len(paired),
                 box_status=Counter(r["optical_status"] for r in paired),modes={})
        for key in ("stock","optical64","narrow"):
            lane=[r[key] for r in paired]
            attempted=[r for r in lane if r["attempted"]]
            out["modes"][key]=dict(clean=sum(r["clean"] for r in lane),
                attempted=len(attempted),abstentions=len(valid)-len(attempted),
                neighbor_hits=sum(bool(r.get("neighbor")) for r in attempted),
                early_mug_contacts=sum(r.get("early_mug_contact") is not None for r in attempted),
                collisions=sum(r.get("collision",False) for r in attempted),
                gaps_mm=Counter(r.get("nominal_gap_mm") for r in attempted),
                reasons=Counter(r["reason"] for r in lane))
        out["pair_gains"]=sum(not r["optical64"]["clean"] and r["narrow"]["clean"] for r in paired)
        out["pair_losses"]=sum(r["optical64"]["clean"] and not r["narrow"]["clean"] for r in paired)
        totals[name]=out
    return totals


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--split",choices=("development","holdout"),default="holdout")
    a=p.parse_args()
    files=sorted(a.source.glob(f"{a.split}_[0-9][0-9].json"))
    if not files:
        p.error("result shards not found")
    rows=[r for f in files for r in json.loads(f.read_bytes())]
    print(json.dumps(summary(rows),ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
