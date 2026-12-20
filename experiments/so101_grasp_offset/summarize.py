"""Reduce paired grasp-offset simulations; use --split development for scratch seeds."""
import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(rows):
    out={}
    for name in ("all",*dict.fromkeys(r["case"] for r in rows)):
        s=[r for r in rows if name=="all" or r["case"]==name]
        valid=[r for r in s if r["status"]!="invalid"]
        ready=[r for r in valid if r["status"]=="evaluated"]
        res=dict(total=len(s),valid=len(valid),cup_abstentions=len(valid)-len(ready),
                 optical_status=Counter(r["optical_status"] for r in ready))
        for key in ("optical64","narrow","offset64"):
            lane=[r[key] for r in ready]
            attempts=[x for x in lane if x["attempted"]]
            res[key]=dict(attempted=len(attempts),abstained=len(valid)-len(attempts),
                clean=sum(x["clean"] for x in lane),strict_body_clean=sum(x["strict_body_clean"] for x in lane),
                contacts=sum(bool(x.get("neighbor")) for x in attempts),
                early_mug=sum(bool(x.get("early_mug_contact")) for x in attempts),
                offsets_mm=Counter(x["offset_mm"] for x in attempts),
                reasons=Counter(x["reason"] for x in lane))
        res["rescues_vs_baseline"]=sum(r["offset64"]["strict_body_clean"] and not r["optical64"]["strict_body_clean"] for r in ready)
        res["losses_vs_baseline"]=sum(r["optical64"]["strict_body_clean"] and not r["offset64"]["strict_body_clean"] for r in ready)
        res["offset_only_vs_narrow"]=sum(r["offset64"]["strict_body_clean"] and not r["narrow"]["strict_body_clean"] for r in ready)
        res["narrow_only_vs_offset"]=sum(r["narrow"]["strict_body_clean"] and not r["offset64"]["strict_body_clean"] for r in ready)
        out[name]=res
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--split",default="holdout",choices=("development","holdout"))
    a=p.parse_args()
    ps=sorted(a.directory.glob(f"{a.split}_[0-9][0-9].json"))
    if not ps:
        p.error("result shards not found")
    rows=[r for f in ps for r in json.loads(f.read_bytes())]
    print(json.dumps(summarize(rows),indent=2,ensure_ascii=False))
