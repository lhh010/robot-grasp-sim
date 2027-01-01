"""SO-101 collection and virtual instruments. Keep ground truth out of the screen."""
from multiprocessing import get_context

import numpy as np

from robot_grasp.so101 import box_support, probe_intervals, region_probe
from robot_grasp.so101 import region_trials as trials, scale_region as base, weighing_area as area

SEEDS = {"dev": range(9491000, 9491004), "holdout": range(9490100, 9490112)}
OBJECTS = {"dev": (("box", 37, 43), ("box", 52, 58), ("cylinder", 45, 51)),
           "holdout": base.OBJECTS["holdout"]}
MASSES = (135, 140, 145, 155)
WIDTHS = (72, 88, box_support.WIDTH_MM)
POSE = (0, 0, 0)


def jobs(split):
    return [(split, *obj, seed, mass, 1.) for seed in SEEDS[split]
            for obj in OBJECTS[split] for mass in MASSES]


def collect(root, split, workers):
    out = root / split
    out.mkdir(exist_ok=False)
    cohort = jobs(split)
    n = len(MASSES)
    tasks = [(out / f"{i:03}.xz", cohort[i:i+n]) for i in range(0, len(cohort), n)]
    with get_context("spawn").Pool(workers, maxtasksperchild=3) as pool:
        for i, _ in enumerate(pool.imap_unordered(base.collect_pair, tasks), 1):
            print(split, i * n, "of", len(cohort), flush=True)


def measure(row):
    """Recover the observed ball center and the active load on each plate."""
    xy = region_probe.observe(row)[:2]  # Includes frame and single-contact checks.
    if np.max(np.abs(np.subtract(xy, row["point"]))) > .15:
        raise ValueError("probe outside sphere fit budget")
    contacts = area.pack(row["contacts"])
    return {w: (*xy, float(np.mean(area.integrate(contacts, POSE, w)))) for w in WIDTHS}


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    row = base.sensor.simulate(("dev", "box", 52, 58, 9499000, 145, 1.), parity=True)
    base.write_json(root / "smoke.json", base.smoke_record(row))
    # The 72 mm reference uses the original recorded probe. Capture fresh
    # observations at every location needed by the two larger scans.
    rows, samples = [], {}
    with region_probe.Probe() as probe:
        for width in WIDTHS[1:]:
            def read(x, y):
                if (x, y) not in samples:
                    record = probe.measure(x, y)
                    samples[x, y] = measure(record)
                    rows.append(record)
                return samples[x, y][width]

            for offset in trials.OFFSETS:
                if probe_intervals.calibrate(offset, read, half_mm=width / 2) is None:
                    raise ValueError(f"invalid {width} mm scan at {offset}")
    trials.write_xz(root / "probe.xz", rows)
    print("probe locations", len(rows), flush=True)
    perimeter(root)


def perimeter(root):
    """Include any additional points requested after a 96 -> 72 mm perimeter failure."""
    rows = []
    known = samples(root)
    with region_probe.Probe() as probe:
        def read(x, y):
            if (x, y) not in known:
                record = probe.measure(x, y)
                known[x, y] = measure(record)
                rows.append(record)
            return known[x, y][72]

        for offset in trials.OFFSETS:
            if box_support.calibrate(offset, read) is not None:
                raise ValueError("failed perimeter accepted")
    trials.write_xz(root / "perimeter.xz", rows)


def samples(root, name="probe.xz"):
    result = {}
    for row in trials.read_xz(root / name):
        key = tuple(row["point"])
        if key in result:
            raise ValueError("duplicate probe position")
        result[key] = measure(row)
    return result


def scan(observations, seed, offset, width):
    """Replay one empty-plate scan. An open perimeter changes the actual load mask."""
    rng = np.random.default_rng([947, seed, trials.OFFSETS.index(offset)])
    flip = int(rng.integers(88))
    cache = {}

    def replay(fault=None):
        visits, trace = {}, []

        def read(x, y):
            point = (x, y)
            if point not in cache:
                cache[point] = (rng.uniform(-.5, .5, 2), rng.normal(0, 2, 3))
            jitter, noise = cache[point]
            lookup = 72 if fault == "perimeter" else width
            u, v, load = observations[point][lookup]
            i = visits.get(point, 0)
            visits[point] = i + 1
            load += noise[i]
            if len(trace) == flip:
                if fault == "flip":
                    load = 100 - load
                elif fault == "missing":
                    return None
                elif fault == "position":
                    return x + .7, v, load
            if fault == "corner" and point == inner_corner:
                load = 0.
            trace.append(point)
            return u + jitter[0], v + jitter[1], load

        if width == box_support.WIDTH_MM:
            region = box_support.calibrate(offset, read)
        else:
            region = probe_intervals.calibrate(offset, read, half_mm=width / 2)
        return None if region is None else list(map(list, region)), trace

    region, trace = replay()
    result = dict(offset_mm=list(offset), region=region, positions=len(set(trace)), reads=len(trace))
    if width == box_support.WIDTH_MM:
        inner_corner = trace[64] if len(trace) > 64 else None
        recovered, extra = replay("flip")
        result.update(recovered=region is not None and region == recovered, flip_reads=len(extra),
                      rejected={k: replay(k)[0] is None
                                for k in ("corner", "perimeter", "missing", "position")})
    return result


def conversions(args, scale, stream, packets, *, correlated=False, lane_fault=False, stray=False):
    """Simulate ten conversions of each retained signal. Keep the original first read."""
    _, shape, w, h, seed, _, _ = args
    gain, zero, _ = base.table_scale.device(seed)
    rng = np.random.default_rng([9491, seed, w, h, int(shape == "box")])
    sigma = 2 if stream == "nominal" else 6
    noise = rng.normal(0., sigma, (len(scale), 10))
    result = []
    for step, arrival, value in packets:
        idx = step // 10 - 1
        signal = zero + gain * scale[idx]
        next_noise = noise[idx, 1:]
        if correlated:
            # Unit-variance common component with correlation sqrt(.5) to read 1.
            common = (value - signal + noise[idx, 0]) / np.sqrt(2)
            next_noise = (common + next_noise) / np.sqrt(2)
        readings = np.r_[value, signal + next_noise]
        if lane_fault:
            readings[::2] -= 20 * gain
        if stray:
            readings += 20 * gain
        result.append((step, arrival, readings))
    return result
