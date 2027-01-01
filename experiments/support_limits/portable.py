"""Verify frozen bench data across platforms without relaxing any decisions."""
import json
import math
from experiments.support_limits import run


def compare(actual,expected):
    changes = 0
    for x,y in zip(actual,expected,strict=True):
        a,b = x["errors"].copy(),y["errors"]
        for field in ("cop_mm","shift_mm"):
            u,v = a[field],b[field]
            if not (math.isfinite(u) and math.isfinite(v)):
                raise ValueError("nonfinite distance")
            if u!=v:
                if math.nextafter(u,v)!=v:
                    raise ValueError(f"distance drift in {field}")
                changes += 1
                a[field] = v
        if dict(x,errors=a)!=y:
            raise ValueError("other case drift")
    return changes


def verify(split):
    run.check_dev(run.ROOT)
    folder = run.ROOT/split
    rows = [r for p in sorted(folder.glob("[0-9]*.xz")) for r in run.trials.read_xz(p)]
    result,cases = run.analyze(rows,split)
    if result!=json.loads((folder/"summary.json").read_bytes()):
        raise ValueError("summary drift")
    return compare(cases,run.trials.read_xz(folder/"cases.json.xz"))


if __name__=="__main__":
    for key in ("dev","holdout"):
        print(key,verify(key),"one-ULP differences")
