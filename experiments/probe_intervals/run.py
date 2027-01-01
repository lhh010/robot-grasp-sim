"""Reproduce the bounded-error probe experiment without changing the frozen baselines."""
import argparse
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from robot_grasp.so101 import region_trials as trials, scale_region as original
from robot_grasp.so101 import square_calibration as fixed
from robot_grasp.so101 import probe_intervals as candidate, region_guard

ROOT = Path("experiments/probe_intervals")
SEEDS = {"dev": range(9481000, 9481004), "holdout": range(9480100, 9480112)}
MASSES = (135, 140, 145, 155)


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
    with get_context("spawn").Pool(workers, maxtasksperchild=3) as pool:
        for i, _ in enumerate(pool.imap_unordered(original.collect_pair, tasks), 1):
            print(split, i * len(MASSES), "of", len(cohort), flush=True)


def scan(samples, seed, offset):
    """Same draws as region_calibration.compare.wider_noise, shared by all modes."""
    rng = np.random.default_rng([947, seed, trials.OFFSETS.index(offset)])
    flip = int(rng.integers(88))
    cache = {}

    def replay(method, fault=None, corner=None):
        visits = {}
        trace = []

        def read(x, y):
            key = (x, y)
            if key not in cache:
                u, v, g = samples[key]
                xy = (u, v) + rng.uniform(-.5, .5, 2)
                cache[key] = (*xy, g + rng.normal(0, 2, 3))
            u, v, loads = cache[key]
            i = visits.get(key, 0)
            visits[key] = i + 1
            g = loads[i]
            j = len(trace)
            trace.append(key)
            if fault == "corner" and key == corner:
                g = 0.
            if j == flip:
                if fault == "flip":
                    g = 100 - g
                elif fault == "missing":
                    return None
                elif fault == "outside":
                    u = x + .7
            return u, v, g

        region = method(offset, read)
        return region, trace

    pooled, trace = replay(candidate.calibrate)
    single, single_trace = replay(lambda c, r: candidate.calibrate(c, r, pool=False))
    legacy, _ = replay(trials.calibration.calibrate)
    if single_trace != trace:
        raise ValueError("probe ablation changed the sampling order")
    flipped, extra = replay(candidate.calibrate, "flip")
    # First inner corner follows all four eight-position bisections.
    corner = trace[64] if len(trace) > 64 else None
    rejected = {fault: replay(candidate.calibrate, fault, corner)[0] is None
                for fault in ("corner", "missing", "outside")}
    pooled, single, legacy = (None if r is None else list(map(list, r)) for r in (pooled, single, legacy))
    return dict(offset_mm=list(offset), pooled=pooled, single=single, legacy=legacy,
                positions=len(set(trace)), reads=len(trace), flip_at=flip,
                recovered=flipped is not None and list(map(list, flipped)) == pooled, flip_reads=len(extra),
                rejected=rejected)


def devices(samples, probe, seed):
    xy, loads = fixed.measurements(probe, seed)
    result = []
    for offset in trials.OFFSETS:
        device = scan(samples, seed, offset)
        if offset in original.OFFSETS[8]:
            box = region_guard.fixed_rectangle(fixed.calibrate(xy, loads, offset))
            device["fixed"] = None if box is None else list(map(list, box))
        result.append(device)
    return result


def evaluate(row, scans):
    # The original evaluator verifies first frame, contacts and actuator values.
    case = trials.evaluate(row, [dict(offset_mm=s["offset_mm"], region_mm=s["pooled"])
                                 for s in scans])
    for stream in original.STREAMS:
        record = case[stream]
        votes = record["votes"]
        for k in original.OFFSETS:
            votes[f"pooled_{k}"] = votes.pop(f"calibrated_{k}")
        for key in ("single", "legacy", "fixed"):
            votes[key] = [trials.calibration.screen(record["scale"]["light"], case["bounds_mm"], s[key])
                          for s in scans if tuple(s["offset_mm"]) in original.OFFSETS[8]]
    return case


def paired(cases, method):
    """Paired counts and seed-block intervals for light coverage at 8 mm."""
    blocks = {}
    for case in cases:
        if case["args"][-2] >= 145:
            continue
        votes = case["stress"]["votes"]
        old, new = (all(v is True for v in votes[m]) for m in (method, "pooled_8"))
        block = blocks.setdefault(case["args"][4], [0, 0])
        block[0] += new and not old
        block[1] += old and not new
    delta = np.array([a-b for a, b in blocks.values()])
    draws = np.random.default_rng(948).integers(len(delta), size=(10000, len(delta)))
    gained, lost = map(sum, zip(*blocks.values()))
    return dict(gained=gained, lost=lost,
                interval=np.quantile(delta[draws].sum(axis=1), [.025, .975]).tolist())


def gate(result):
    physics = result["physics"]
    if physics["strict"] != result["n"] or physics["collision"]:
        return False
    for scans in result["scans"].values():
        for s in scans:
            if (s["pooled"] is None or not s["recovered"] or not all(s["rejected"].values())
                    or (s["positions"], s["reads"], s["flip_reads"]) != (44, 88, 89)):
                return False
    for totals in result["totals"].values():
        for k in original.OFFSETS:
            z = totals[f"pooled_{k}"]
            if z["heavy_as_light"] or z["leaked"]:
                return False
    z = result["totals"]["stress"]["pooled_8"]
    return z["by_mass"]["135"] * 2 >= result["per_mass"] and not result["paired"]["single"]["lost"]


def analyze(rows, split):
    historical = split == "history"
    expected = trials.jobs("holdout") if historical else jobs(split)
    if [tuple(row["args"]) for row in rows] != expected:
        raise ValueError("incomplete or reordered cohort")
    seeds = trials.SEEDS["holdout"] if historical else SEEDS[split]
    samples = trials.probe_samples(trials.ROOT)
    probe = trials.read_xz(fixed.ROOT / "probe.xz")
    scans = {str(k): devices(samples, probe, k) for k in seeds}
    cases = [evaluate(row, scans[str(row["args"][4])]) for row in rows]
    physics = {k: sum(bool(r.get("outcome", {}).get(k)) for r in rows)
               for k in ("strict", "released", "collision", "high", "alarm", "stop")}
    physics["rejected"] = sum(r.get("gate") != "admitted" for r in rows)
    totals = {stream: {m: trials.counts(cases, stream, m) for m in cases[0][stream]["votes"]}
              for stream in original.STREAMS}
    paired_stats = {k: paired(cases, k) for k in ("single", "legacy", "fixed")}
    if historical:
        ref = json.loads((trials.ROOT / "comparison.json").read_bytes())["holdout"]["totals"]
        for key, old in (("legacy", "adaptive_05_075"), ("fixed", "fixed_05_075")):
            if totals["stress"][key] != ref[old]:
                raise ValueError("historical baseline drift")
    result = dict(n=len(cases), per_mass=len(cases)//(5 if historical else len(MASSES)),
                  physics=physics, totals=totals, paired=paired_stats, scans=scans)
    result["passed"] = gate(result)
    return result, cases


def manifest(root):
    inputs = [Path(__file__), Path(candidate.__file__), Path(trials.__file__),
              Path(original.__file__), Path(original.sensor.__file__), Path(original.table_scale.__file__),
              Path(region_guard.__file__), Path(fixed.__file__), Path(fixed.e.__file__),
              Path(trials.calibration.__file__), Path(trials.region_probe.__file__),
              Path(original.vision.__file__), ROOT / "PROTOCOL.md",
              trials.ROOT / "probe.xz", fixed.ROOT / "probe.xz", root / "smoke.json",
              *sorted((root / "dev").glob("*.xz")), root / "dev/summary.json"]

    def digest(path):
        data = path.read_bytes()
        if path.suffix != ".xz":
            data = data.replace(b"\r\n", b"\n")
        return hashlib.sha256(data).hexdigest()

    return {f"{p.parent.name}/{p.name}" if p != root / "smoke.json" else "smoke.json": digest(p)
            for p in inputs}


def check_dev(root):
    if not json.loads((root / "dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    if manifest(root) != json.loads((root / "frozen.json").read_bytes()):
        raise ValueError("frozen inputs changed")


def replay(root, split, verify):
    if split == "holdout":
        check_dev(root)
    out = root / split
    source = trials.ROOT / "holdout" if split == "history" else out
    rows = [r for path in sorted(source.glob("[0-9]*.xz")) for r in trials.read_xz(path)]
    result, cases = analyze(rows, split)
    summary, details = out / "summary.json", out / "cases.json.xz"
    if verify:
        if result != json.loads(summary.read_bytes()) or cases != trials.read_xz(details):
            raise ValueError("replay drift")
        if split == "dev" and result["passed"]:
            check_dev(root)
    else:
        out.mkdir(exist_ok=True)
        original.write_json(summary, result)
        trials.write_xz(details, cases)
        if split == "dev" and result["passed"]:
            original.write_json(root / "frozen.json", manifest(root))
    print(split, "passed", result["passed"], result["physics"])
    for method in ("legacy", "fixed", "single", "pooled_8"):
        print(method, result["totals"]["stress"][method])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect", "verify"))
    parser.add_argument("--split", choices=("history", *SEEDS), default="dev")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=5)
    opt = parser.parse_args()
    if opt.action == "prepare":
        opt.root.mkdir(parents=True, exist_ok=False)
        row = original.sensor.simulate(("dev", "box", 37, 43, 9489000, 145, 1.), parity=True)
        original.write_json(opt.root / "smoke.json", original.smoke_record(row))
        return
    if opt.action == "collect" and opt.split != "history":
        collect(opt.root, opt.split, opt.workers)
    replay(opt.root, opt.split, opt.action == "verify")


if __name__ == "__main__":
    main()
