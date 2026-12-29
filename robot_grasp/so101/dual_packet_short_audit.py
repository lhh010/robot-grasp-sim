"""Post-hoc archive of delivered history for short baseline warning windows."""
import argparse
import json
import lzma
from pathlib import Path

import numpy as np
from robot_grasp.so101 import dual_packet_evidence as d


def audit(folder):
    rows=[]
    for p in sorted(folder.glob("*/*.xz")):
        for row in json.loads(lzma.decompress(p.read_bytes())):
            x=d.verify(row)
            if x["group"]!="failed" or x["lead_ms"] is None or x["lead_ms"]>=d.SHORT:
                continue
            run=row["runs"][0]
            keep,noise,gap=d.n.v.channel(row["args"])
            deadline=run["intervention"]["planned"]["place"]
            packets=[]
            for j,t in enumerate(run["telemetry"]["trace"]):
                if t[1]!="place" or t[0]+d.DELAY>deadline:
                    continue
                force=np.maximum(0.,np.asarray(t[2:4])+noise[j]).tolist() if keep[j] else None
                packets.append(dict(source=t[0],arrival=t[0]+d.DELAY,usable=t[0]+d.DELAY+1,
                    lead_ms=2*(deadline+1-(t[0]+d.DELAY+1)),force_N=force,
                    opening_mm=float(t[5]+gap[j]) if keep[j] else None,
                    meaning="missing" if force is None else "high" if max(force)>2 else "low"))
            high=[p["lead_ms"] for p in packets if p["meaning"]=="high"]
            rows.append(dict(args=x["args"],baseline=x["pair"],deadline=deadline,lead_ms=x["lead_ms"],
                             high_leads_ms=high,packets=packets))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--read",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    d.f.live.m.write(a.out,audit(a.read))
