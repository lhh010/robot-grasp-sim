"""SO-101 grasp-height/direction sweep at fixed force and controller."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import json

import numpy as np

from robot_grasp.robots.continuous_transfer import OUT, TARGET, context, infer, write_json
from robot_grasp.so101.fast_slip import FastSlipTrial

ITEMS = ("bottle", "mug")
DEV = tuple(range(4800100, 4800108))
HOLDOUT = tuple(range(4850100, 4850120))
GEOMETRIES = ((0, 0), (-8, 0), (-4, 0), (4, 0), (8, 0),
              (0, -24), (0, -12), (0, 12), (0, 24),
              (-4, -12), (-4, 12), (4, -12), (4, 12))


class GeometryTrial(FastSlipTrial):
    """Adjust world vertical and yaw relative to the existing perceived pose."""
    shift = (0, 0)

    def grasp_geometry(self):
        h, yaw, xy = super().grasp_geometry()
        dz, dyaw = self.shift
        return h + dz / 1000., yaw + dyaw, xy


def run_case(job):
    item, seed, hypotheses, doses = job
    e = GeometryTrial(TARGET, item)
    e.reset(seed)
    obs = e.observe()
    with np.load(OUT/"actors.npz", allow_pickle=False) as weights:
        a = infer(context(TARGET, item, obs["pick_xy_m"], obs["yaw_deg"]), dict(weights), "adapt_15")
    rows = []
    for offset in hypotheses:
        start = len(rows)
        for dose in doses:
            e.reset(seed)
            e.shift = offset
            r = e.assay(a, "learned", dose)
            rows.append(dict(r, height_offset_mm=offset[0], yaw_offset_deg=offset[1]))
        assert len({(r["eligible"], r["prefix"], r["pulse_start_s"])
                    for r in rows[start:]}) == 1
    return rows


def run(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [r for batch in pool.map(run_case, jobs) for r in batch]


def lock_from_dev(rows):
    """Prefer completed hard-dose placements; ties go to smaller, sparser offsets."""
    lock = {}
    for item in ITEMS:
        def rank(offset):
            dz, dyaw = offset
            g = [r for r in rows if (r["item"], r["height_offset_mm"], r["yaw_offset_deg"])
                 == (item, dz, dyaw)]
            assert len(g) == len(DEV)
            # Abstain rather than select a nonzero offset with no successes.
            return (-sum(r["success"] for r in g), abs(dz) / 4 + abs(dyaw) / 12,
                    sum(r["reason"] == "damage" for r in g),
                    sum(r["loaded_desk_contact_in_carry"] for r in g), dz, dyaw)
        lock[item] = list(min(GEOMETRIES, key=rank))
    return lock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("development", "holdout"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "development":
        # The hypotheses were fixed before looking at this development split.
        rows = run([(i,s,GEOMETRIES,(1.,)) for i,s in product(ITEMS,DEV)], args.workers)
        lock = lock_from_dev(rows)
        write_json(args.out/"development.json", rows)
        write_json(args.out/"lock.json", lock)
    else:
        dev = json.loads((args.out/"development.json").read_text(encoding="utf-8"))
        lock = json.loads((args.out/"lock.json").read_text(encoding="utf-8"))
        assert lock == lock_from_dev(dev)
        rows = run([(i,s,tuple(dict.fromkeys(((0,0),tuple(lock[i])))),(0.,.65,1.))
                    for i,s in product(ITEMS,HOLDOUT)], args.workers)
        write_json(args.out/"holdout.json", rows)
    print(lock)


if __name__ == "__main__":
    main()
