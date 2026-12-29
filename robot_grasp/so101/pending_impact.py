"""Retrospective confirmation of suspicious placement impacts."""
import json
import lzma
from pathlib import Path
import numpy as np
from robot_grasp.so101 import bilateral_confirm as c

w = c.w


def pending(trace, keep, noise, end):
    low = expiry = None
    for j, x in enumerate(trace):
        t = x[0] + w.d.DELAY
        if t > end:
            break
        if expiry is not None and t > expiry:
            return expiry + 1
        if not keep[j] or x[1] != "place":
            low = None
            continue
        v = np.asarray(x[2:4]) + noise[j]
        if expiry is not None:
            if max(v) > 2:
                return t + 1
            expiry = None
        if min(v) > 2:
            if low != t - w.d.STRIDE:
                return t + 1
            expiry = t + 20
        low = t if max(v) < .25 else None
    if expiry is not None and expiry <= end:
        return expiry + 1


def score(row):
    x = c.evaluate(row)
    if x["group"] in ("early","reject"):
        return x
    r = row["runs"][0]
    info = r["intervention"]
    deadline = info["planned"]["place"]
    end = min(deadline,info["abort"]["step"]-1) if info["abort"] else deadline
    trace = r["telemetry"]["trace"]
    keep, noise, _ = w.d.n.v.channel(row["args"])
    for ms in (0,*w.BURSTS):
        hit = pending(trace,w.mask(trace,keep,deadline,ms),noise,end)
        a = x[str(ms)]
        lead = 2*(deadline+1-hit) if hit else None
        a["pending"] = max((t for t in (lead,a["gap1"]) if t is not None),default=None)
        if not (a["checked"] or 0) <= (a["pending"] or 0) <= (a["bilateral"] or 0):
            raise ValueError("lead invariant")
    return x


def audit(root, expected):
    cases = []
    for p in sorted(root.rglob("*.xz")):
        rows = json.loads(lzma.decompress(p.read_bytes()))
        cases.extend(score(r) for r in (rows if isinstance(rows,list) else [rows]))
    if sorted(tuple(x["args"]) for x in cases) != sorted(expected):
        raise ValueError("wrong cohort")
    out = {}
    for g in ("failed","released","alarm"):
        rows = [x for x in cases if x["group"] == g]
        stats = out[g] = {"n":len(rows)}
        for k in ("gap1","bilateral","checked","pending"):
            stats[k] = [sum(w.adverse(x,k,b) for x in rows) for b in ([0],w.BURSTS)]
        stats["changes"] = [x for x in rows if any(
            x[str(t)]["bilateral"] != x[str(t)]["pending"] for t in (0,*w.BURSTS))]
    return out


if __name__ == "__main__":
    sources = [w.d.ROOT, *map(Path,("experiments/bounded_gap","experiments/burst_warning",
                                    "experiments/bilateral_confirm"))]
    print(json.dumps({str(i):audit(root/"holdout",mod.jobs("holdout"))
                      for i,(root,mod) in enumerate(zip(sources,(w.d,w.b,w,c)),28)},indent=2))
