"""Summarize a frozen v0.37 result folder: python summarize.py PATH."""
import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(rows):
    result={}
    for label in ("all",*dict.fromkeys(r["case"] for r in rows)):
        block=[r for r in rows if label=="all" or label==r["case"]]
        valid=[r for r in block if r["status"]!="invalid initial geometry"]
        compared=[r for r in valid if r["status"]=="evaluated"]
        out=dict(total=len(block), valid=len(valid), camera_abstentions=len(valid)-len(compared))
        out["paired"] = Counter(
            ("pass" if r["stock"]["clean"] else "fail")+"→"+("pass" if r["oracle"]["clean"] else "fail")
            for r in compared)
        for mode in ("stock","oracle"):
            rs=[r[mode] for r in compared]
            out[mode]=dict(clean=sum(r["clean"] for r in rs),attempted=sum(r["attempted"] for r in rs),
                           neighbor_robot=sum(r.get("first_robot_contact") is not None for r in rs),
                           contact_other=sum(bool(r.get("neighbor")) and r.get("first_robot_contact") is None for r in rs),
                           any_collision=sum(r.get("collision",False) for r in rs),
                           upright=sum(r.get("upright",False) for r in rs),
                           deltas=Counter(r["delta_deg"] for r in rs if r["attempted"]),
                           abstentions=len(valid)-sum(r["attempted"] for r in rs))
        result[label]=out
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--split",choices=("development","holdout"),default="holdout")
    a=p.parse_args()
    ps=sorted(a.path.glob(f"{a.split}_[0-9][0-9].json"))
    if not ps:
        p.error("no result shards")
    rows=[r for f in ps for r in json.loads(f.read_text())]
    print(json.dumps(summarize(rows),ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
