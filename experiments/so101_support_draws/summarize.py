"""Render the predeclared paired comparisons; resample whole fixture blocks."""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

def summarize(rows):
    by_mode = {}
    fixtures = {}
    for r in rows:
        key = r["seed"], r["item"]
        group = by_mode.setdefault(r["mode"], {})
        assert key not in group
        group[key] = r
        fixture = (r["start"], r["yaw"], r["pose_error_m_deg"])
        assert fixtures.setdefault(key, fixture) == fixture
    keys = sorted(fixtures)
    seeds = sorted({s for s, _ in keys})
    items = sorted({i for _, i in keys})
    assert len(seeds)==12 and len(items)==5 and len(keys)==60
    success = {m:np.array([bool(group[k]["success"]) for k in keys]).reshape(12,5)
               for m, group in by_mode.items()}
    for m, group in by_mode.items():
        tab = {i:int(success[m][:,j].sum()) for j,i in enumerate(items)}
        print(m,int(success[m].sum()),sum(r["collision"] for r in group.values()),
              dict(Counter(r["reason"] for r in group.values())),tab)
    rng=np.random.default_rng(410)
    boot=rng.integers(0,len(seeds),size=(10000,len(seeds)))
    def pair(a,b):
        d=success[a].astype(int)-success[b].astype(int)
        interval=np.quantile(100*d.mean(axis=1)[boot].mean(axis=1),[.025,.975])
        return int(np.count_nonzero(d==1)),int(np.count_nonzero(d==-1)),round(float(100*d.mean()), 2),tuple(float(x) for x in np.round(interval, 2))
    for s in (4250100,4250101,4250102):
        a=f"adapt_5_{s}"
        for b in (f"scratch_5_{s}","zero","v020_rule","v020_transfer","v020_shared"):
            print("paired",a,b,pair(a,b))
    for a,b in (("zero","v020_transfer"),("adapt_15","scratch_15"),("adapt_15","v020_rule")):
        print("paired",a,b,pair(a,b))

if __name__=="__main__":
    path = Path(sys.argv[1])
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            summarize(json.load(stream))
    else:
        summarize(json.loads(path.read_text(encoding="utf-8")))
