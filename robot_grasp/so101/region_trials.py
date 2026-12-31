"""Reproducible paired trials for the four-edge calibration experiment."""
import argparse
import hashlib
import json
import lzma
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from robot_grasp.so101 import region_calibration as calibration, region_probe
from robot_grasp.so101 import edge_independent, scale_region as original
from robot_grasp.vision import novel_depth_proposals as vision

ROOT = Path("experiments/region_calibration")
SEEDS = {"dev": range(9471000, 9471004), "holdout": range(9470100, 9470112)}
MASSES = (135, 140, 145, 150, 155)
OFFSETS = tuple(o for offsets in original.OFFSETS.values() for o in offsets)


def jobs(split):
    return [(split, *obj, seed, mass, 1.) for seed in SEEDS[split]
            for obj in original.OBJECTS[split] for mass in MASSES]


def collect(root, split, workers):
    if split == "holdout":
        check_dev(root)
    if not json.loads((root / "smoke.json").read_bytes())["parity"]:
        raise ValueError("observer parity failed")
    out = root / split
    out.mkdir(exist_ok=False)
    cohort = jobs(split)
    tasks = [(out / f"{i:03}.xz", cohort[i:i+len(MASSES)])
             for i in range(0, len(cohort), len(MASSES))]
    # Periodically release native renderer resources on large sweeps.
    with get_context("spawn").Pool(workers, maxtasksperchild=3) as pool:
        for i, _ in enumerate(pool.imap_unordered(original.collect_pair, tasks), 1):
            print(split, i * len(MASSES), "of", len(cohort), flush=True)


def read_xz(path):
    return json.loads(lzma.decompress(path.read_bytes()))


def write_xz(path, value):
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(lzma.compress(data, preset=3))


def scan(root):
    """Cache physical measurements only at points requested by the search."""
    rows, samples = [], {}
    with region_probe.Probe() as probe:
        def read(x, y):
            if (x, y) not in samples:
                row = probe.measure(x, y)
                rows.append(row)
                samples[x, y] = region_probe.observe(row)
            return samples[x, y]

        for offset in OFFSETS:
            if calibration.calibrate(offset, read) is None:
                raise ValueError(f"inconsistent noiseless scan at {offset}")
    write_xz(root / "probe.xz", rows)
    print("unique probe positions", len(rows))


def probe_samples(root):
    samples = {}
    for row in read_xz(root / "probe.xz"):
        point = tuple(row["point"])
        observation = region_probe.observe(row)
        if point in samples or np.max(np.abs(np.subtract(point, observation[:2]))) > .15:
            raise ValueError("duplicate or mislocalized probe")
        samples[point] = observation
    return samples


def register(samples, seed, index):
    """Replay normal, one inverted reading, and a permanently lost inner corner."""
    offset = OFFSETS[index]
    rng = np.random.default_rng([947, seed, index])
    flip_at = int(rng.integers(88))
    cache = {}

    def run(fault=None, lost_corner=None):
        trace = []
        visits = {}

        def read(x, y):
            key = (x, y)
            if key not in cache:
                u, v, g = samples[key]
                xy = (u, v) + rng.uniform(-.2, .2, 2)
                cache[key] = (*xy, g + rng.normal(0, 2, 3))
            u, v, loads = cache[key]
            visit = visits.get(key, 0)
            visits[key] = visit + 1
            g = loads[visit]
            if fault == "flip" and len(trace) == flip_at:
                g = 100 - g
            if fault == "corner" and key == lost_corner:
                g = 0.
            trace.append(key)
            return u, v, g

        return calibration.calibrate(offset, read), trace

    region, trace = run()
    if region is None or len(trace) != 88 or len(set(trace)) != 44:
        raise ValueError("invalid probe scan")
    lost_corner = trace[64]  # First inner-inner query after four eight-point searches.
    flipped, extra = run("flip")
    failed, _ = run("corner", lost_corner)
    return dict(offset_mm=list(offset), region_mm=list(map(list, region)), reads=len(trace), flip_at=flip_at,
                flip_reads=len(extra), recovered=region == flipped, corner_rejected=failed is None)


def evaluate(row, scans):
    # Recompute the original decision, including its frame, contact and drive checks.
    reference = original.evaluate(row)
    box = original.bounds(edge_independent.decode(row["depth"]))
    bounds = None if box is None else ((box - vision.CAM[:2]) * 1000).tolist()
    result = dict(args=row["args"], bounds_mm=bounds, excluded_g=reference.get("excluded_g"))
    regions = {tuple(s["offset_mm"]): s["region_mm"] for s in scans}
    for stream in original.STREAMS:
        old = reference[stream]
        local = old["local"]["light"]
        votes = dict(local=[local], aligned=[original.screen(
            local, reference["gaps_mm"]["0"][0], calibration.CONTOUR_MM)])
        for k, offsets in original.OFFSETS.items():
            votes[f"guard_{k}"] = old[f"guard_{k}"]
            votes[f"calibrated_{k}"] = [
                calibration.screen(local, bounds, regions[o]) for o in offsets]
        votes["wide_8"] = [original.screen(local, gap, 9) for gap in reference["gaps_mm"]["8"]]
        result[stream] = dict(scale=old["local"], votes=votes)
    return result


def counts(cases, stream, method):
    light = heavy_as_light = missing = leaked = 0
    by_mass = {}
    for case in cases:
        mass = case["args"][-2]
        votes = case[stream]["votes"][method]
        any_light = any(v is True for v in votes)
        hit = all(v is True for v in votes) if mass < 145 else any_light
        key = str(mass)
        by_mass[key] = by_mass.get(key, 0) + hit
        light += mass < 145 and hit
        heavy_as_light += mass >= 145 and hit
        missing += None in votes
        leaked += any_light and case["excluded_g"] is not None and case["excluded_g"] > 5
    return dict(light=light, heavy_as_light=heavy_as_light, missing=missing,
                leaked=leaked, by_mass=by_mass)


def gate(summary):
    physics = summary["physics"]
    if physics["strict"] != summary["n"] or physics["collision"]:
        return False
    for scans in summary["scans"].values():
        if any(not s["recovered"] or not s["corner_rejected"] or s["flip_reads"] != 89
               for s in scans):
            return False
    for totals in summary["totals"].values():
        for k in original.OFFSETS:
            z = totals[f"calibrated_{k}"]
            if z["heavy_as_light"] or z["leaked"] or z["by_mass"]["135"] * 2 < summary["per_mass"]:
                return False
        if totals["calibrated_8"]["by_mass"]["135"] <= totals["guard_8"]["by_mass"]["135"]:
            return False
    return summary["totals"]["stress"]["local"]["heavy_as_light"] > 0


def intervals(cases, seeds):
    delta = []
    for seed in seeds:
        subset = [c for c in cases if c["args"][4] == seed]
        old = counts(subset, "stress", "guard_8")
        new = counts(subset, "stress", "calibrated_8")
        delta.append([new["light"] - old["light"], old["heavy_as_light"] - new["heavy_as_light"]])
    index = np.random.default_rng(947).integers(len(seeds), size=(10000, len(seeds)))
    values = np.asarray(delta)[index].sum(axis=1)
    ci = np.quantile(values, [.025, .975], axis=0)
    return dict(light_gain=ci[:, 0].tolist(), blocked=ci[:, 1].tolist())


def analyze(rows, split, samples, historical=False):
    cohort = original.jobs(split) if historical else jobs(split)
    if [tuple(row["args"]) for row in rows] != cohort:
        raise ValueError("incomplete or reordered cohort")
    seeds = (original.SEEDS if historical else SEEDS)[split]
    scans = {str(s): [register(samples, s, i) for i in range(len(OFFSETS))] for s in seeds}
    cases = [evaluate(row, scans[str(row["args"][4])]) for row in rows]
    methods = cases[0]["stress"]["votes"]
    totals = {s: {method: counts(cases, s, method) for method in methods}
              for s in original.STREAMS}
    physics = {k: sum(bool(r.get("outcome", {}).get(k)) for r in rows)
               for k in ("strict", "collision", "released", "high", "alarm", "stop")}
    physics["rejected"] = sum(r.get("gate") != "admitted" for r in rows)
    nm = 2 if historical else len(MASSES)
    groups = [rows[i:i+nm] for i in range(0, len(rows), nm)]
    mismatch = {k: sum(any(r.get(k) != g[0].get(k) for r in g[1:]) for g in groups)
                for k in ("depth", "path_hash")}
    summary = dict(n=len(rows), per_mass=len(groups), across_mass_mismatch=mismatch,
                   physics=physics, scans=scans, totals=totals,
                   stress_8_intervals=intervals(cases, seeds))
    summary["passed"] = gate(summary)
    return summary, cases


def manifest(root):
    files = [Path(__file__), Path(calibration.__file__), Path(region_probe.__file__),
             Path(original.__file__), Path(original.sensor.__file__),
             Path(original.table_scale.__file__), Path(vision.__file__), Path(edge_independent.__file__),
             ROOT / "PROTOCOL.md", root / "smoke.json", root / "probe.xz",
             *sorted((root / "dev").glob("*.xz")), root / "dev/summary.json"]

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
        raise ValueError("frozen calibration changed")


def replay(root, split, verify, historical=False):
    if not historical and split == "holdout":
        check_dev(root)
    source = (original.ROOT if historical else root) / split
    out = root / "regression" / split if historical else source
    rows = [r for path in sorted(source.glob("[0-9]*.xz")) for r in read_xz(path)]
    summary, cases = analyze(rows, split, probe_samples(root), historical)
    results, details = out / "summary.json", out / "cases.json.xz"
    freeze = not historical and split == "dev" and summary["passed"]
    if verify:
        if summary != json.loads(results.read_bytes()) or cases != read_xz(details):
            raise ValueError("calibration replay drift")
        if freeze:
            check_dev(root)
    else:
        out.mkdir(parents=True, exist_ok=True)
        original.write_json(results, summary)
        write_xz(details, cases)
        if freeze:
            original.write_json(root / "frozen.json", manifest(root))
    print(out, summary["physics"], "passed", summary["passed"])
    print("stress", summary["totals"]["stress"]["calibrated_8"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect", "regression", "verify"))
    parser.add_argument("--split", choices=tuple(SEEDS), default="dev")
    parser.add_argument("--historical", action="store_true", help="verify an original-cohort replay")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=5)
    opt = parser.parse_args()
    root = opt.root
    if opt.historical and opt.action != "verify":
        parser.error("--historical only applies to verify")
    if opt.action == "prepare":
        root.mkdir(parents=True, exist_ok=False)
        row = original.sensor.simulate(("dev", "box", 37, 43, 9479000, 145, 1.), parity=True)
        original.write_json(root / "smoke.json", original.smoke_record(row))
        scan(root)
        return
    if opt.action == "collect":
        collect(root, opt.split, opt.workers)
    replay(root, opt.split, opt.action == "verify", opt.historical or opt.action == "regression")


if __name__ == "__main__":
    main()
