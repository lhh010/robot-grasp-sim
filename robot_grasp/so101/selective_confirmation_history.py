"""Frozen alpha.16 diagnostic on exactly seven prior alpha.14 short-lead contexts."""
import argparse
from pathlib import Path
import json
import lzma
from robot_grasp.so101 import selective_confirmation as s

def select():
    rows=s.v.load(Path("experiments/carry_intervention/holdout"),"holdout")
    chosen=[]
    for row in rows:
        if not row["runs"]: continue
        b=row["runs"][0]
        event=b["telemetry"]["events"].get("jaw_collision")
        a=b["intervention"]["alarm"]["first"]
        if event and a and 0<event["step"]-a["step"]<50:
            chosen.append((row["args"],2*(event["step"]-a["step"]),a))
    assert len(chosen)==7
    return chosen

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    chosen=select()
    rows=[]
    for args,lead,prior in chosen:
        row=s.simulate(args,s.MODES,"place_bilateral")
        s.verify(row)
        row["historical_lead_ms"]=lead;row["historical_alarm"]=prior
        rows.append(row)
        print(args,lead,[r["collision"] for r in row["runs"]],flush=True)
    (a.out/"rows.json.xz").write_bytes(lzma.compress(s.c.canonical(rows),preset=4))
    s.f.live.m.write(a.out/"summary.json",s.summarize(rows))
if __name__=="__main__":main()
