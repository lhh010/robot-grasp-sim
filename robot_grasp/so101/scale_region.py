"""Paired offline footprint checks for a partially instrumented desk."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import edge_independent, scale_region_sensor as sensor, table_scale
from robot_grasp.vision import novel_depth_proposals as vision

ROOT = Path("experiments/scale_region")
SEEDS = {"dev": range(9461000, 9461004), "holdout": range(9460100, 9460112)}
OBJECTS = {
    "dev": (("box", 37, 43), ("box", 47, 53), ("cylinder", 45, 51)),
    "holdout": (("box", 34, 40), ("box", 43, 50), ("box", 52, 58),
                ("cylinder", 40, 47), ("cylinder", 49, 56)),
}
STREAMS = ("nominal", "stress")
OFFSETS = {0: [(0, 0)], 2: list(product((-2, 2), repeat=2)), 8: list(product((-8, 8), repeat=2))}
MARGINS = {"edge": 0, "guard": 3}


def jobs(split):
    return [(split, shape, w, h, seed, mass, 1.) for seed in SEEDS[split]
            for shape, w, h in OBJECTS[split] for mass in (135, 155)]


def write_json(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def smoke_record(row):
    return {k: row[k] for k in ("args", "parity", "trajectory", "frames", "plan", "outcome")}


def collect_pair(task):
    path, pair = task
    rows = [sensor.simulate(args) for args in pair]
    data = json.dumps(rows, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(lzma.compress(data, preset=3))


def collect(root, split, workers):
    if split == "holdout":
        check_dev(root)
    if not json.loads((root / "smoke.json").read_bytes())["parity"]:
        raise ValueError("observer parity failed")
    out = root / split
    out.mkdir(exist_ok=False)
    cohort = jobs(split)
    tasks = [(out / f"{i:03}.xz", cohort[i:i+2]) for i in range(0, len(cohort), 2)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(collect_pair, tasks))


def bounds(depth):
    """Axis-aligned extent of *all* visible foreground in calibrated world metres."""
    if vision.propose(depth)["status"] != "proposed":
        return None
    roi = depth[vision.ROI:-vision.ROI, vision.ROI:-vision.ROI]
    v, u = np.nonzero(vision.CAM[2] - roi > .005)
    xy = vision.world_xy(u, v, roi[v, u].astype(float))
    return np.array([xy.min(axis=0), xy.max(axis=0)])


def clearance(box, offset_mm):
    if box is None:
        return None
    center = np.asarray(sensor.CENTER) + np.asarray(offset_mm) / 1000
    # Round only sub-picometre conversion noise at the inclusive boundary.
    return round(float(1000 * (sensor.HALF_M - np.max(np.abs(box - center)))), 10)


def screen(light, gap_mm, margin_mm):
    return light if gap_mm is not None and gap_mm >= margin_mm else None


def evaluate(row):
    depth = edge_independent.decode(row["depth"])
    if edge_independent.sha(depth) != row["frames"][0]:
        raise ValueError("first frame mismatch")
    box = bounds(depth)
    gaps = {str(k): [clearance(box, offset) for offset in offsets] for k, offsets in OFFSETS.items()}
    case = dict(args=row["args"], gaps_mm=gaps)
    admitted = row.get("gate") == "admitted"
    if admitted:
        if (len(row["contacts"]) != row["plan"]["approach"] or
                sensor.region_trace(row["contacts"]) != (row["scale"], row["full"])):
            raise ValueError("contact record mismatch")
        drive = np.asarray(row["drive100"])
        if drive.shape != (50, 2) or not np.allclose(drive, .95, rtol=0, atol=1e-9):
            raise ValueError("lift drive mismatch")
        # Offline diagnostic only. Neither the pose nor the full load enters screen().
        case["excluded_g"] = float(np.median(np.subtract(row["full"], row["scale"])[20:70]))

    for stream in STREAMS:
        values = {}
        for name, field in (("full", "full"), ("local", "scale")):
            if admitted:
                packets, calib = table_scale.sample(dict(args=row["args"], scale=row[field]), stream)
                values[name] = table_scale.decide(packets, calib, row["plan"]["approach"])
            else:
                values[name] = dict(light=None, reason="reject")
        for mode, margin in MARGINS.items():
            for k, distances in gaps.items():
                values[f"{mode}_{k}"] = [screen(values["local"]["light"], d, margin) for d in distances]
        case[stream] = values
    return case


def envelope(votes, mass):
    """For reporting only: any false light on heavy, unanimous coverage on light."""
    return (any if mass == 155 else all)(v is True for v in votes)


def stats(cases, stream):
    masses = [c["args"][-2] for c in cases]
    records = [c[stream] for c in cases]

    def counts(votes):
        return table_scale.counts(list(zip(masses, votes, strict=True)))

    total = {name: counts([v[name]["light"] for v in records]) for name in ("full", "local")}
    for mode in MARGINS:
        for k, offsets in OFFSETS.items():
            key = f"{mode}_{k}"
            groups = [v[key] for v in records]
            selected = [envelope(v, m) for v, m in zip(groups, masses)]
            z = counts(selected)
            z["missing"] = sum(None in v for v in groups)
            z["blocked"] = total["local"]["heavy_as_light"] - z["heavy_as_light"]
            z["lost"] = total["local"]["light"] - z["light"]
            if k:
                z["directions"] = [dict(offset_mm=list(offset), **counts([v[i] for v in groups]))
                                   for i, offset in enumerate(offsets)]
            total[key] = z
    return total


def gate(n, physics, totals):
    if physics["strict"] != n or physics["collision"]:
        return False
    for stream in STREAMS:
        z = totals[stream]
        if z["full"]["heavy_as_light"]:
            return False
        for name in ("guard_0", "guard_2"):
            if z[name]["heavy_as_light"] or z[name]["light"] < n / 8:
                return False
    return totals["stress"]["local"]["heavy_as_light"] > 0


def intervals(cases):
    seeds = SEEDS["holdout"]
    blocks = [stats([c for c in cases if c["args"][4] == s], "stress") for s in seeds]
    indices = np.random.default_rng(946).integers(len(seeds), size=(10000, len(seeds)))
    results = {}
    for name in blocks[0]:
        if name in ("full", "local"):
            continue
        results[name] = {}
        for metric in ("blocked", "lost"):
            counts = np.array([b[name][metric] for b in blocks])
            results[name][metric] = np.quantile(counts[indices].sum(axis=1), [.025, .975]).tolist()
    return results


def analyze(rows, split):
    if [tuple(r["args"]) for r in rows] != jobs(split):
        raise ValueError("incomplete or reordered cohort")
    cases = [evaluate(r) for r in rows]
    totals = {s: stats(cases, s) for s in STREAMS}
    physics = {k: sum(bool(r.get("outcome", {}).get(k)) for r in rows)
               for k in ("strict", "success", "collision", "high", "released", "alarm", "stop")}
    physics["rejected"] = sum(r.get("gate") != "admitted" for r in rows)
    summary = dict(n=len(rows), physics=physics, totals=totals, passed=gate(len(rows), physics, totals))
    if split == "holdout":
        summary["stress_intervals"] = intervals(cases)
        summary["stress_by_shape"] = {}
        for shape, w, h in OBJECTS[split]:
            subset = [c for c in cases if tuple(c["args"][1:4]) == (shape, w, h)]
            values = stats(subset, "stress")
            summary["stress_by_shape"][f"{shape}_{w}x{h}"] = {
                k: {metric: v[metric] for metric in ("light", "heavy_as_light", "missing")}
                for k, v in values.items()
            }
    return summary, cases


def manifest(root):
    files = [Path(__file__), Path(sensor.__file__), Path(table_scale.__file__), ROOT / "PROTOCOL.md",
             root / "smoke.json", *sorted((root / "dev").glob("*.xz")), root / "dev/summary.json"]
    def digest(path):
        data = path.read_bytes()
        if path.suffix != ".xz":
            data = data.replace(b"\r\n", b"\n")
        return hashlib.sha256(data).hexdigest()

    return {p.name: digest(p) for p in files}


def check_dev(root):
    if not json.loads((root / "dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    if manifest(root) != json.loads((root / "frozen.json").read_bytes()):
        raise ValueError("frozen inputs changed")


def replay(root, split, verify):
    out = root / split
    rows = [r for p in sorted(out.glob("[0-9]*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    summary, cases = analyze(rows, split)
    results, details = out / "summary.json", out / "cases.json.xz"
    if verify:
        if (summary != json.loads(results.read_bytes()) or
                cases != json.loads(lzma.decompress(details.read_bytes()))):
            raise ValueError("replay drift")
        if split == "dev" and summary["passed"]:
            check_dev(root)
    else:
        write_json(results, summary)
        details.write_bytes(lzma.compress(json.dumps(cases, sort_keys=True, allow_nan=False).encode()))
        if split == "dev" and summary["passed"]:
            write_json(root / "frozen.json", manifest(root))
    print(split, summary["physics"], "passed", summary["passed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "collect", "verify"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--split", choices=tuple(SEEDS), default="dev")
    parser.add_argument("--workers", type=int, default=4)
    opt = parser.parse_args()
    if opt.action == "smoke":
        if (opt.root / "smoke.json").exists():
            raise ValueError("use a fresh output directory")
        row = sensor.simulate(("dev", "box", 37, 43, 9469000, 135, 1.), parity=True)
        opt.root.mkdir(parents=True, exist_ok=True)
        write_json(opt.root / "smoke.json", smoke_record(row))
        print("control parity", row["parity"])
        return
    if opt.action == "collect":
        collect(opt.root, opt.split, opt.workers)
    elif opt.split == "holdout":
        check_dev(opt.root)
    replay(opt.root, opt.split, opt.action == "verify")


if __name__ == "__main__":
    main()
