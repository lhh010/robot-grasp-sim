"""Retrospective stress test of the frozen alpha.30 rule on earlier archives."""
import json
import lzma
from pathlib import Path

from robot_grasp.so101 import burst_warning as w


def audit(root, jobs):
    cases = [w.evaluate(row) for p in sorted(root.rglob("*.xz"))
             for row in json.loads(lzma.decompress(p.read_bytes()))]
    if sorted(tuple(x["args"]) for x in cases) != sorted(jobs):
        raise ValueError("archive does not match expected cohort")
    out = {}
    for group in ("failed", "released", "alarm", "early", "reject"):
        rows = [x for x in cases if x["group"] == group]
        out[group] = {"n": len(rows)}
        if group in ("early", "reject"):
            continue
        for mode in w.MODES:
            out[group][mode] = [
                sum(w.adverse(x, mode, windows) for x in rows)
                for windows in ([0], w.BURSTS)
            ]
        out[group]["changed"] = [
            x for x in rows if any(w.adverse(x, "bilateral", windows)
                                   != w.adverse(x, "gap1", windows)
                                   for windows in ([0], w.BURSTS))
        ]
    return out


if __name__ == "__main__":
    results = {
        "alpha28": audit(w.d.ROOT / "holdout", w.d.jobs("holdout")),
        "alpha29": audit(Path("experiments/bounded_gap/holdout"), w.b.jobs("holdout")),
    }
    print(json.dumps(results, sort_keys=True, indent=2))
