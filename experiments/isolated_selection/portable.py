"""Independent Windows replay, leaving the original exact verifier intact."""
import hashlib
import json
import math
import re
from pathlib import Path

from . import run

GEOMETRY = re.compile(
    r"modes/(fixed|active)/(choice|trace/\d+/candidates/\d+)/(xy_mm/[01]|gap_mm|opening_mm)"
)


def compare(a, b, path=""):
    if type(a) is not type(b):
        raise ValueError(f"type drift at {path}")
    if isinstance(a, dict):
        if a.keys()!=b.keys():
            raise ValueError(f"fields changed at {path}")
        entries = a.keys()
    elif isinstance(a, list):
        if len(a)!=len(b):
            raise ValueError(f"length drift at {path}")
        entries = range(len(a))
    else:
        if isinstance(a, float) and not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError(f"nonfinite at {path}")
        if a==b:
            return 0,0.
        if isinstance(a, float) and GEOMETRY.fullmatch(path) and abs(a-b)<=2e-13:
            return 1,abs(a-b)
        raise ValueError(f"result changed at {path}")
    count, worst = 0,0.
    for key in entries:
        n, diff = compare(a[key],b[key],f"{path}/{key}" if path else str(key))
        count += n
        worst = max(worst,diff)
    return count,worst


def verify(split):
    folder = run.ROOT/split
    expected = run.bench.read_xz(folder/"cases.xz")
    cases = [run.evaluate(row)[0] for p in sorted(folder.glob("[0-9]*.xz"))
             for row in run.bench.read_xz(p)]
    compare(run.summarize(cases,split), json.loads((folder/"summary.json").read_bytes()))
    times = json.loads((folder/"timing_ns.json").read_bytes())
    changes, worst = 0,0.
    for case, ref, costs in zip(cases,expected,times,strict=True):
        if set(costs)!=set(run.policy.MODES) or not all(type(t) is int and t>0 for t in costs.values()):
            raise ValueError("invalid timing record")
        n,diff = compare(case,ref)
        changes += n
        worst = max(worst,diff)
    print(split,len(cases),changes,worst)


if __name__=="__main__":
    for line in (run.ROOT/"archive.sha256").read_text(encoding="utf8").splitlines():
        digest,name = line.split(maxsplit=1)
        data = Path(name).read_bytes()
        if Path(name).suffix not in (".xz",".png"):
            data = data.replace(b"\r\n",b"\n")
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError(f"archive changed at {name}")
    run.preflight.verify()
    run.check_dev(run.ROOT)
    for group in ("smoke","dev","holdout"):
        verify(group)
