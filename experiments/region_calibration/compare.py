"""Post-freeze 8 mm comparison with the alpha.79 fixed scan, on identical targets."""
import argparse
import json

import numpy as np

from robot_grasp.so101 import region_guard, region_trials as t, square_calibration as fixed
from robot_grasp.so101 import square_confirmation as confirmation

OFFSETS = t.original.OFFSETS[8]


def fixed_regions(probe, centers, seed):
    # Preserve alpha.79's noise draws. Only scale its added localization error.
    xy, loads = fixed.measurements(probe, seed)
    return {budget: [fixed.calibrate(points, loads, offset) for offset in OFFSETS]
            for budget, points in (("05", xy), ("02", centers + .4 * (xy - centers)))}


def wider_noise(samples, seed, offset):
    """Stress the *unchanged* 0.35 mm acceptance budget, never clamp positions."""
    rng = np.random.default_rng([947, seed, t.OFFSETS.index(offset)])
    rng.integers(88)  # Same sequence as region_trials.register.
    cache = {}

    def read(x, y):
        if (x, y) not in cache:
            u, v, g = samples[x, y]
            pos = (u, v) + rng.uniform(-.5, .5, 2)
            cache[x, y] = [(*pos, z) for z in g + rng.normal(0, 2, 3)]
        return cache[x, y].pop(0)

    return t.calibration.calibrate(offset, read)


def compare(name, samples, probe, centers):
    if name == "confirm":
        source = fixed.ROOT / name
        rows = [r for path in sorted(source.glob("[0-9]*.xz")) for r in t.read_xz(path)]
        if [tuple(r["args"]) for r in rows] != confirmation.jobs():
            raise ValueError("alpha.79 cohort mismatch")
        scans = {str(k): [t.register(samples, k, i) for i in range(len(t.OFFSETS))]
                 for k in confirmation.SEEDS}
        cases = [t.evaluate(r, scans[str(r["args"][4])]) for r in rows]
    else:
        root = t.ROOT / name
        scans = json.loads((root / "summary.json").read_bytes())["scans"]
        cases = t.read_xz(root / "cases.json.xz")
        source = fixed.ROOT / "holdout"

    grids, adaptive, wider = {}, {}, {}
    for key, records in scans.items():
        seed = int(key)
        grids[seed] = fixed_regions(probe, centers, seed)
        adaptive[seed] = [r["region_mm"] for r in records if tuple(r["offset_mm"]) in OFFSETS]
        wider[seed] = [wider_noise(samples, seed, d) for d in OFFSETS]

    paired = []
    for case in cases:
        seed = case["args"][4]
        box = np.asarray(case["bounds_mm"]) if case["bounds_mm"] is not None else None
        local = case["stress"]["scale"]["light"]
        votes = {}
        for budget, limits in grids[seed].items():
            votes[f"fixed_{budget}_3"] = [
                local if box is not None and fixed.inside(box, edges, 3) else None
                for edges in limits]
            votes[f"fixed_{budget}_075"] = [
                t.calibration.screen(local, box, region_guard.fixed_rectangle(edges))
                for edges in limits]
        votes["adaptive_02_3"] = [
            local if box is not None and region is not None and
            np.all(box[0] >= np.array(region[0]) + 3) and
            np.all(box[1] <= np.array(region[1]) - 3) else None for region in adaptive[seed]]
        votes["adaptive_02_075"] = case["stress"]["votes"]["calibrated_8"]
        votes["adaptive_05_075"] = [t.calibration.screen(local, box, r) for r in wider[seed]]
        paired.append(dict(case, stress=dict(votes=votes)))

    if name != "holdout":
        reference = json.loads((source / "summary.json").read_bytes())["cases"]
        for case, row in zip(paired, reference, strict=True):
            if (case["args"] != row["args"] or
                    case["stress"]["votes"]["fixed_05_3"] != row["calibrated"]):
                raise ValueError("alpha.79 reference drift")
    totals = {k: t.counts(paired, "stress", k) for k in paired[0]["stress"]["votes"]}
    failed = {}
    for budget in ("02", "05"):
        failed[f"fixed_{budget}"] = sum(r is None for v in grids.values() for r in v[budget])
    for mode, regions in (("adaptive_02", adaptive), ("adaptive_05", wider)):
        failed[mode] = sum(r is None for values in regions.values() for r in values)
    return dict(n=len(paired), scans=4 * len(scans), failed=failed, totals=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    t.check_dev(t.ROOT)
    samples = t.probe_samples(t.ROOT)
    probe = t.read_xz(fixed.ROOT / "probe.xz")
    centers = np.array([fixed.center(fixed.codec.decode(x["frame"])) for x in probe])
    data = {name: compare(name, samples, probe, centers)
            for name in ("regression/holdout", "confirm", "holdout")}
    out = t.ROOT / "comparison.json"
    if args.verify:
        if data != json.loads(out.read_bytes()):
            raise ValueError("paired comparison drift")
    else:
        t.original.write_json(out, data)
    for name, group in data.items():
        print(name, group["failed"], {k: v["light"] for k, v in group["totals"].items()})


if __name__ == "__main__":
    main()
