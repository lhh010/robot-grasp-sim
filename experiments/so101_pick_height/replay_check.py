"""Audit original replay against merged v062 archive and zero-height path rebuild."""
import gzip
import json
from pathlib import Path
from robot_grasp.so101 import retention_chronology as r
from experiments.so101_pick_height.archive import rows

def main():
    out=[]
    root=Path(__file__).parent.parent/"so101_retention_chronology"
    for row in rows("replay"):
        old=json.loads(gzip.decompress((root/f"replay-{row['seed']}-0.json.gz").read_bytes()))[0]
        a=row["lanes"]["extension"];prev=old["lanes"]["extension"]
        score={n:v for n,v in a.items() if n not in ("footprint","chronology","acquired_tick","onset_phase","damage_event","legacy_first")}
        orig={n:v for n,v in prev.items() if n not in ("retention","trace")}
        exact=score==orig and a["chronology"]==r.chronology(prev) and a["legacy_first"]==prev["trace"]["first"]
        out.append(dict(seed=row["seed"],score_event_exact=exact,observer_exact=row["plain_exact"],
            zero_digest_exact=row["height_check"]["zero_path_exact"],path=a["path"],height_status=row["height_status"]))
    assert len(out)==2 and all(x["score_event_exact"] and x["observer_exact"] and x["zero_digest_exact"] for x in out)
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
