"""Rebuild fits and summary after unpacking this experiment's raw records."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile

import numpy as np

from robot_grasp.so101 import fixture_budget as f


def check(root):
    def load(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    source = json.loads((f.ct.OUT / "source.json").read_text(encoding="utf-8"))
    x, y = f.ct.matrix(source, False)
    w = f.ct.ridge(x, y, 14.)
    idx = f.checked_index(load("support.json"))
    saved = load("fits.json")
    np.testing.assert_allclose(w, saved["source"], atol=1e-12, rtol=1e-10)
    for d in f.DESIGNS:
        for j in f.DRAWS:
            a = f.fit(idx, w, d, j)
            b = saved["actors"][f"{d}_{j}"]
            np.testing.assert_allclose(a["local"], b["local"], atol=1e-12, rtol=1e-10)
            if a["yaw"]["bounds"] != b["yaw"]["bounds"] or set(a["omit"]) != set(b["omit"]):
                raise ValueError("Fit support differs")
            np.testing.assert_allclose(
                [a["yaw"]["beta"], a["yaw"]["ridge"], *(a["omit"][k] for k in sorted(a["omit"]))],
                [b["yaw"]["beta"], b["yaw"]["ridge"], *(b["omit"][k] for k in sorted(b["omit"]))],
                atol=1e-12, rtol=1e-10,
            )
    rows = load("holdout.json")
    f.check_results(rows, saved["actors"])
    for r in rows:
        name = r["mode"]
        if name == "v020_rule":
            continue
        ctx = f.ct.context_row(r)
        a = f.ct.infer(ctx, {"source": w}, "zero")
        if name in saved["actors"]:
            fit = saved["actors"][name]
            local = np.asarray(fit["local"])
            base = f.ct.infer(ctx, {"source": w, name: local}, name)
            a, _ = f.yr.adjust(ctx, r["item"], base, fit["yaw"], w, local)
        np.testing.assert_allclose(a, r["action"], atol=1e-10, rtol=1e-8)
    if f.summary(rows, saved["actors"]) != load("summary.json"):
        raise ValueError("Saved summary did not reproduce")
    return len(idx), len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        for name in ("support.json", "holdout.json", "fits.json", "summary.json"):
            path = args.root / name
            raw = path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix(".json.gz").read_bytes())
            (target / name).write_bytes(raw)
        print("Verified support and holdout records:", *check(target))
