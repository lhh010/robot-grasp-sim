"""Replay paired plate widths and two readout budgets on the same SO-101 contacts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.probe_intervals import run as previous
from experiments.box_support import bench
from robot_grasp.so101 import box_support, plate_readout, region_calibration as guard
from robot_grasp.so101 import region_trials as trials, scale_region as base, table_scale

ROOT = Path("experiments/box_support")
SENSORS = {"72": 72, "88": 88, "96": 96, "mismatch": 72, "burst": 96,
           "correlated": 96, "lane_fault": 96, "missing": 96, "stray": 96}


def scans(root, seeds):
    old = trials.probe_samples(trials.ROOT)
    observations = bench.samples(root)
    extra = bench.samples(root, "perimeter.xz")
    if observations.keys() & extra.keys():
        raise ValueError("overlapping probe archives")
    observations.update(extra)
    results = {}
    for seed in seeds:
        device = {str(w): [bench.scan(observations, seed, offset, w) for offset in trials.OFFSETS]
                  for w in bench.WIDTHS[1:]}
        device["72"] = []
        for offset in trials.OFFSETS:
            s = previous.scan(old, seed, offset)
            device["72"].append(dict(offset_mm=s["offset_mm"], region=s["pooled"],
                                     positions=s["positions"], reads=s["reads"]))
        results[str(seed)] = device
    return results


def readouts(args, scales, stream, deadline):
    signals = {w: table_scale.sample(dict(args=args, scale=scales[w]), stream) for w in bench.WIDTHS}
    decisions = {str(w): table_scale.decide(*signals[w], deadline) for w in bench.WIDTHS}
    packets, calib = signals[96]
    # The mismatch control deliberately uses the narrow sensor with the wide mask.
    decisions["mismatch"] = decisions["72"]
    for method in ("burst", "correlated", "lane_fault", "stray"):
        burst = bench.conversions(args, scales[96], stream, packets,
                                  **({method: True} if method != "burst" else {}))
        decisions[method] = plate_readout.decide(burst, calib, deadline)
    decisions["missing"] = plate_readout.decide([], calib, deadline)
    return decisions


def evaluate(row, device):
    # Also checks raw depth hash, original contact integration and fixed drive.
    reference = base.evaluate(row)
    deadline = row["plan"]["approach"] if row.get("gate") == "admitted" else None
    case = score(row, device, deadline)
    for stream in base.STREAMS:
        if case[stream]["readouts"]["72"] != reference[stream]["local"]:
            raise ValueError("narrow sensor mismatch")
    return case


def score(row, device, deadline):
    """Compare sensor budgets on a checked contact record, independent of robot outcomes."""
    depth = trials.edge_independent.decode(row["depth"])
    box = base.bounds(depth)
    bounds = None if box is None else ((box - base.vision.CAM[:2]) * 1000).tolist()
    admitted = deadline is not None
    excluded = {str(w): None for w in bench.WIDTHS}
    if admitted:
        packed = bench.area.pack(row["contacts"])
        scales = {w: bench.area.integrate(packed, bench.POSE, w) for w in bench.WIDTHS[1:]}
        scales[72] = row["scale"]
        for w, values in scales.items():
            excluded[str(w)] = float(np.median(np.subtract(row["full"], values)[20:70]))
    case = dict(args=row["args"], bounds_mm=bounds, excluded_g=excluded)
    for stream in base.STREAMS:
        if admitted:
            decisions = readouts(row["args"], scales, stream, deadline)
        else:
            decisions = {m: dict(light=None, reason="reject") for m in SENSORS}
        votes = {}
        for method, decision in decisions.items():
            key = "96" if method == "mismatch" else str(SENSORS[method])
            for k, offsets in base.OFFSETS.items():
                votes[f"{method}_{k}"] = [
                    guard.screen(decision["light"], bounds, s["region"])
                    for s in device[key] if tuple(s["offset_mm"]) in offsets]
        case[stream] = dict(readouts=decisions, votes=votes)
    return case


def counts(cases, stream, method, k=8):
    width = str(SENSORS[method])
    records = [dict(c, excluded_g=c["excluded_g"][width]) for c in cases]
    return trials.counts(records, stream, f"{method}_{k}")


def paired(cases, old, new):
    blocks = {}
    for case in cases:
        if case["args"][-2] < 145:
            votes = case["stress"]["votes"]
            a, b = (all(v is True for v in votes[f"{m}_8"]) for m in (old, new))
            block = blocks.setdefault(case["args"][4], [0, 0])
            block[0] += b and not a
            block[1] += a and not b
    delta = np.array([a-b for a, b in blocks.values()])
    draw = np.random.default_rng(949).integers(len(delta), size=(10000, len(delta)))
    gained, lost = map(sum, zip(*blocks.values()))
    return dict(gained=gained, lost=lost,
                interval=np.quantile(delta[draw].sum(axis=1), [.025, .975]).tolist())


def geometry(cases):
    result = {}
    for shape, width, height in dict.fromkeys(tuple(c["args"][1:4]) for c in cases):
        group = [c for c in cases if c["args"][1:4] == [shape, width, height]]
        light = [c for c in group if c["args"][-2] < 145]
        result[f"{shape}_{width}x{height}"] = dict(
            n=len(group), light=len(light),
            lost_support={str(w): sum((c["excluded_g"][str(w)] or 0) > 5 for c in group)
                          for w in bench.WIDTHS},
            lost_light={str(w): sum((c["excluded_g"][str(w)] or 0) > 5 for c in light)
                        for w in bench.WIDTHS},
            stress={m: counts(group, "stress", m) for m in SENSORS})
    return result


def valid_scans(devices):
    if not devices:
        return False
    for device in devices.values():
        if [tuple(s["offset_mm"]) for s in device["96"]] != list(trials.OFFSETS):
            return False
        for s in device["96"]:
            if (not box_support.valid_region(s["region"])
                    or (s["positions"], s["reads"], s["flip_reads"]) != (44, 88, 89)
                    or not s["recovered"] or set(s["rejected"]) != {"corner", "perimeter", "missing", "position"}
                    or not all(s["rejected"].values())):
                return False
    return True


def gate(result):
    p = result["physics"]
    if p["strict"] != result["n"] or p["released"] != result["n"] or p["collision"]:
        return False
    if not valid_scans(result["scans"]):
        return False
    for totals in result["totals"].values():
        for k in base.OFFSETS:
            for m in ("96", "burst", "correlated"):
                z = totals[f"{m}_{k}"]
                if z["heavy_as_light"] or z["leaked"]:
                    return False
    if any(result["accepted_faults"].values()):
        return False
    boxes = result["geometry"]["box_52x58"]
    totals = result["totals"]["stress"]
    return (not boxes["lost_support"]["96"] and
            all(boxes["stress"][m]["light"] * 2 >= boxes["light"] and
                totals[f"{m}_8"]["light"] > totals["72_8"]["light"] for m in ("96", "burst")))


def analyze(root, rows, split):
    historical = split == "history"
    expected = previous.jobs("holdout") if historical else bench.jobs(split)
    if [tuple(r["args"]) for r in rows] != expected:
        raise ValueError("incomplete or reordered cohort")
    devices = scans(root, previous.SEEDS["holdout"] if historical else bench.SEEDS[split])
    cases = [evaluate(row, devices[str(row["args"][4])]) for row in rows]
    if historical:
        old = trials.read_xz(previous.ROOT / "holdout/cases.json.xz")
        for c, ref in zip(cases, old, strict=True):
            for stream in base.STREAMS:
                if (c["args"] != ref["args"] or c[stream]["readouts"]["72"] != ref[stream]["scale"]
                        or any(c[stream]["votes"][f"72_{k}"] != ref[stream]["votes"][f"pooled_{k}"]
                               for k in base.OFFSETS)):
                    raise ValueError("historical baseline drift")
    physics = {k: sum(bool(r.get("outcome", {}).get(k)) for r in rows)
               for k in ("strict", "released", "collision", "high", "alarm", "stop")}
    physics["rejected"] = sum(r.get("gate") != "admitted" for r in rows)
    totals = {s: {f"{m}_{k}": counts(cases, s, m, k) for m in SENSORS for k in base.OFFSETS}
              for s in base.STREAMS}
    accepted = {m: sum(c[s]["readouts"][m]["light"] is not None for c in cases for s in base.STREAMS)
                for m in ("lane_fault", "missing")}
    result = dict(n=len(cases), physics=physics, scans=devices, totals=totals,
                  geometry=geometry(cases), accepted_faults=accepted,
                  paired={f"{a}_to_{b}": paired(cases, a, b)
                          for a, b in (("72", "96"), ("72", "burst"), ("96", "burst"))})
    result["passed"] = gate(result)
    return result, cases


def manifest(root):
    modules = (bench, previous, box_support, plate_readout, bench.probe_intervals, bench.area,
               bench.region_probe, trials, trials.edge_independent, guard, table_scale,
               base, base.sensor, base.vision)
    paths = [Path(__file__), ROOT / "PROTOCOL.md", trials.ROOT / "probe.xz",
             *(Path(module.__file__) for module in modules)]
    records = [root / name for name in ("smoke.json", "probe.xz", "perimeter.xz", "dev/summary.json")]
    records.extend(sorted((root / "dev").glob("*.xz")))

    def digest(path):
        data = path.read_bytes()
        if path.suffix != ".xz":
            data = data.replace(b"\r\n", b"\n")
        return hashlib.sha256(data).hexdigest()

    return {p.resolve().relative_to(Path.cwd()).as_posix(): digest(p) for p in paths} | {
        "data/" + p.relative_to(root).as_posix(): digest(p) for p in records}


def check_dev(root):
    summary = json.loads((root / "dev/summary.json").read_bytes())
    if not summary["passed"] or not gate(summary):
        raise ValueError("development gate failed")
    if manifest(root) != json.loads((root / "frozen.json").read_bytes()):
        raise ValueError("frozen inputs changed")


def replay(root, split, verify):
    if split == "holdout":
        check_dev(root)
    folder = root / split
    source = previous.ROOT / "holdout" if split == "history" else folder
    rows = [r for p in sorted(source.glob("[0-9]*.xz")) for r in trials.read_xz(p)]
    result, cases = analyze(root, rows, split)
    summary, details = folder / "summary.json", folder / "cases.json.xz"
    if verify:
        if result != json.loads(summary.read_bytes()) or cases != trials.read_xz(details):
            raise ValueError("replay drift")
        if split == "dev" and result["passed"]:
            check_dev(root)
    else:
        if summary.exists() or details.exists():
            raise ValueError("use a fresh output directory")
        folder.mkdir(exist_ok=True)
        base.write_json(summary, result)
        trials.write_xz(details, cases)
        if split == "dev" and result["passed"]:
            base.write_json(root / "frozen.json", manifest(root))
    print(split, "passed", result["passed"], result["physics"])
    for method in SENSORS:
        print(method, result["totals"]["stress"][f"{method}_8"])
    print("52 mm", result["geometry"]["box_52x58"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "collect", "verify"))
    parser.add_argument("--split", choices=("history", *bench.SEEDS), default="dev")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=5)
    opt = parser.parse_args()
    if opt.action == "prepare":
        return bench.prepare(opt.root)
    if opt.action == "collect" and opt.split != "history":
        if opt.split == "holdout":
            check_dev(opt.root)
        if not json.loads((opt.root / "smoke.json").read_bytes())["parity"]:
            raise ValueError("observer parity failed")
        bench.collect(opt.root, opt.split, opt.workers)
    replay(opt.root, opt.split, opt.action == "verify")


if __name__ == "__main__":
    main()
