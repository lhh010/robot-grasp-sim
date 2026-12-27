"""Read-only chronological audit of loss-sensor archive (no policy changes)."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from robot_grasp.so101 import loss_sensor as l


def audit(folder):
    rows=[r for shape in l.f.s.SHAPES for f in sorted((folder/shape).glob("*.json.gz"))
          for r in json.loads(gzip.decompress(f.read_bytes()))]
    rows=[r for r in rows if r["status"]=="admitted"]
    result={}
    for mass in l.MASSES:
        subset=[r for r in rows if r["args"][-2]==mass]
        if not subset: continue
        z=[r["runs"][0]["boundary"] for r in subset]
        data=dict(n=len(subset),rise_mm_range=[1000*min(x["rise"] for x in z),1000*max(x["rise"] for x in z)],
                  desk_N_range=[min(x["desk"] for x in z),max(x["desk"] for x in z)],modes={})
        for i,mode in enumerate(l.MODES):
            x=[r["runs"][i] for r in subset]
            firsts=Counter(v["phase"]+":"+":".join(v["bodies"]) for run in x for v in run["contacts_bad"])
            data["modes"][mode]=dict(high_load=sum(v["peak"]>2 for v in x),
                release_failure=sum(not v["released"] for v in x),noncollision_failure=sum(not v["success"] and not v["collision"] for v in x),
                collision_pair_first_phase=dict(firsts))
        result[str(mass)]=data
    latency={}
    for channel in l.CHANNELS:
        cases=[r for r in rows if r["args"][-1]==channel and r["runs"][1]["first"]]
        latency[channel]={}
        for i,mode in ((2,"raw"),(3,"median")):
            shifts=[2*(r["runs"][i]["first"]["step"]-r["runs"][1]["first"]["step"])
                    for r in cases if r["runs"][i]["first"]]
            latency[channel][mode]=dict(n=len(shifts),reference_n=len(cases),minimum_ms=min(shifts,default=None),
                      median_ms=float(np.median(shifts)) if shifts else None,maximum_ms=max(shifts,default=None))
    return dict(by_mass=result,latency_by_channel=latency)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--read",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    l.f.live.m.write(a.out,audit(a.read))
