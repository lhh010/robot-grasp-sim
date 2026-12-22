"""Reproducible seed blocks and summary of event ordering."""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
import numpy as np
from robot_grasp.so101 import retention_chronology as r

ROOT=Path(__file__).parent
def encode(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def read(group):
    return [x for p in sorted(ROOT.glob(f"{group}-*.json.gz"))
            for x in json.loads(gzip.decompress(p.read_bytes()))]

def archive(src,group):
    rows=json.loads((src/"rows.json").read_text())
    if group!="historical":
        assert r.summarize(rows,group)==json.loads((src/"summary.json").read_text())
    # Keep complete rows, greedy seed blocks split at a 48 KiB compressed limit.
    for seed in sorted({x["seed"] for x in rows}):
        pack=[];part=0
        for row in [x for x in rows if x["seed"]==seed]:
            trial=gzip.compress(encode(pack+[row]),mtime=0)
            if pack and len(trial)>48000:
                (ROOT/f"{group}-{seed}-{part}.json.gz").write_bytes(gzip.compress(encode(pack),mtime=0))
                part+=1;pack=[]
            pack.append(row)
        if pack:
            (ROOT/f"{group}-{seed}-{part}.json.gz").write_bytes(gzip.compress(encode(pack),mtime=0))
    assert sorted(read(group),key=lambda x:(x["seed"],x["case"]))==sorted(rows,key=lambda x:(x["seed"],x["case"]))
    if group!="historical":
        (ROOT/f"{group}_summary.json").write_bytes(encode(r.summarize(rows,group))+b"\n")

def events(l):
    t=l["retention"]
    c=r.chronology(l)
    if not c["armed"]:
        return c
    out=dict(c)
    if c["both"] is not None:
        b=t["loss"]["both"]["confirmed"];x=b["onset"];y=b["confirmation"]
        out["both_onset_slip_valid"]=sum(x["slip_count"])
        out["both_confirm_slip_valid"]=sum(y["slip_count"])
        a=t["acquired"];last=b["last_bilateral"]
        out["last_bilateral_displacement_mm"]=1000*float(np.linalg.norm(np.array(last["solver_cup_in_hand_m"])-a["solver_cup_in_hand_m"]))
        out["last_bilateral_axial_mm"]=1000*(last["solver_cup_in_hand_m"][2]-a["solver_cup_in_hand_m"][2])
        R=np.array(a["solver_cup_rot_hand"]).T@np.array(last["solver_cup_rot_hand"])
        out["last_bilateral_rotation_deg"]=float(np.rad2deg(np.arccos(np.clip((np.trace(R)-1)/2,-1,1))))
        out["last_bilateral_midpoint_change_mm"]=1000*(last["midpoint_m"]-a["midpoint_m"])
        for event in ("first_jaw","first_desk","damage"):
            if c[event] is not None:
                out[event+"_after_both_onset_ms"]=2*(c[event]-c["both"]["onset"])
                out[event+"_after_both_confirmation_ms"]=2*(c[event]-c["both"]["confirmation"])
    return out

def detailed(rows,group):
    out=[]
    for row in rows:
        for name in ("baseline","extension"):
            l=row["lanes"][name]
            if not l["attempted"]:continue
            if name=="baseline" and row.get("extension")==row.get("baseline"):continue
            e=events(l)
            if "damage" in e:e["damage_tick"]=e.pop("damage")
            out.append(dict(group=group,case=row["case"],seed=row["seed"],lane=name,
                            new=bool(name=="extension" and row.get("extension")!=row.get("baseline")),
                            strict=l["strict_body_clean"],collision=bool(l.get("collision")),
                            damage=bool(l.get("damage")),exact=row.get("historical",{}).get("exact_lanes"),
                            candidate=l.get("candidate"),path=l.get("path"),**e))
    return out

def tally(rows):
    out=Counter()
    for x in rows:
        out.update(n=1,strict=x["strict"],damage=x["damage"],collision=x["collision"],armed=x["armed"])
        if not x["armed"]:continue
        out.update(either=x["either"] is not None,both=x["both"] is not None,
                   jaw=x["first_jaw"] is not None)
        if x["first_jaw"] is not None:
            out.update(jaw_after_both_onset=x.get("first_jaw_after_both_onset_ms",0)>0,
                       jaw_after_both_confirmation=x.get("first_jaw_after_both_confirmation_ms",0)>0)
        if x["both"] is not None:
            out.update(both_before_desk=x.get("first_desk_after_both_onset_ms",0)>0,
                       both_confirm_before_desk=x.get("first_desk_after_both_confirmation_ms",0)>0)
    return out

def compare():
    hist=read("historical");assert len(hist)==21
    hold=read("holdout");assert len(hold)==60
    dev=read("dev");assert len(dev)==10
    replay=read("replay");assert len(replay)==2
    for g,rr in (("holdout",hold),("dev",dev),("replay",replay)):
        assert r.summarize(rr,g)==json.loads((ROOT/f"{g}_summary.json").read_text())
    old=detailed(hist,"historical");fresh=detailed(hold,"holdout")
    new=[x for x in fresh if x["new"]]
    return dict(historical_exact=sum(x["historical"]["exact_lanes"] for x in hist),
        old_collision=tally([x for x in old if x["collision"] and x["exact"]]),
        old_damage=tally([x for x in old if x["damage"] and x["exact"]]),
        fresh_new=tally(new),fresh_new_collision=tally([x for x in new if x["collision"]]),
        fresh_success=tally([x for x in fresh if x["strict"]]),
        baseline_strict=sum(x["lanes"]["baseline"]["strict_body_clean"] for x in hold),
        extension_strict=sum(x["lanes"]["extension"]["strict_body_clean"] for x in hold),
        rows=old+fresh)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("group",choices=("replay","dev","holdout","historical","compare"))
    p.add_argument("--src",type=Path);a=p.parse_args()
    if a.group=="compare":
        print(json.dumps(compare(),indent=2))
    elif a.src:
        archive(a.src,a.group);print(len(read(a.group)))
    else:
        rows=read(a.group)
        if a.group!="historical":
            assert r.summarize(rows,a.group)==json.loads((ROOT/f"{a.group}_summary.json").read_text())
        print(len(rows))
if __name__=="__main__":main()
