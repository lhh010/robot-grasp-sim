"""Compare replay scores, paths and prior contact events to merged v062 archive."""
import json
import gzip
from pathlib import Path
from robot_grasp.so101 import retention_chronology as r
from experiments.so101_preloss_footprint.archive import read

ROOT=Path(__file__).parent.parent/"so101_retention_chronology"

def main():
    out=[]
    for row in read("replay"):
        old=json.loads(gzip.decompress((ROOT/f"replay-{row['seed']}-0.json.gz").read_bytes()))[0]
        l=row["lanes"]["extension"];prev=old["lanes"]["extension"]
        score={n:v for n,v in l.items() if n not in ("footprint","chronology","acquired_tick","onset_phase","damage_event","legacy_first")}
        orig={n:v for n,v in prev.items() if n not in ("retention","trace")}
        exact=score==orig and l["chronology"]==r.chronology(prev) and l["legacy_first"]==prev["trace"]["first"]
        out.append(dict(seed=row["seed"],path=l["path"],score_event_exact=exact,observer_exact=row["plain_exact"],
                        alternative=row["lanes"].get("alternative",{}).get("candidate")))
    assert len(out)==2 and all(x["score_event_exact"] and x["observer_exact"] for x in out)
    print(json.dumps(out,indent=2))

if __name__=="__main__":main()
