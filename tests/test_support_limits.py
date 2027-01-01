from copy import deepcopy
import json
import unittest

import numpy as np

from experiments.support_limits import run, station


class StationTests(unittest.TestCase):
    def test_independent_groups_and_extreme_pose_envelope(self):
        seeds = set().union(*station.bench.SEEDS.values(), *run.arm.previous.SEEDS.values())
        for group, size in (("dev", 96), ("holdout", 480)):
            jobs = station.jobs(group)
            self.assertTrue(seeds.isdisjoint(station.SEEDS[group]))
            seeds.update(station.SEEDS[group])
            self.assertEqual(len(set(jobs)), size)
            for a, b in zip(jobs[::2], jobs[1::2], strict=True):
                self.assertEqual(a[:-1], b[:-1])
                self.assertEqual((a[-1], b[-1]), (0, 4))
                x, y, yaw = np.abs(station.pose(a[4]))
                self.assertTrue(8 <= x <= 10 and 8 <= y <= 10 and 25 <= yaw <= 30)
            with self.assertRaisesRegex(ValueError, "cohort"):
                run.analyze([], group)

    def test_only_one_light_vote_in_eight_is_a_heavy_error(self):
        def case(mass, offset):
            return dict(args=["dev", "box", 52, 58, 1, mass, offset],
                        stress=dict(votes={f"{m}_8": [False] * 4 for m in run.METHODS}))

        cases = [case(m, offset) for m in (140, 145) for offset in (0, 4)]
        cases[0]["stress"]["votes"]["burst_8"] = [True] * 4
        cases[1]["stress"]["votes"]["burst_8"] = [True] * 3 + [None]
        cases[-1]["stress"]["votes"]["burst_8"][-1] = True
        self.assertEqual(run.paired_worst(cases)["burst"],
                         dict(light=0, heavy_as_light=1, missing=1))
        with self.assertRaisesRegex(ValueError, "unmatched"):
            run.paired_worst(cases[::-1])

    def test_development_checks_measurements_faults_and_each_com(self):
        summary = json.loads((run.ROOT / "dev/summary.json").read_bytes())
        self.assertTrue(run.gate(summary))
        for field, value in (("load_g", .101), ("cop_mm", .501), ("shift_mm", .01)):
            result = deepcopy(summary)
            result["max_errors"][field] = value
            self.assertFalse(run.gate(result))
        for group in ("0", "4"):
            result = deepcopy(summary)
            result["groups"][group]["totals"]["nominal"]["burst_2"]["heavy_as_light"] = 1
            self.assertFalse(run.gate(result))
        for key in ("groups", "scans"):
            result = deepcopy(summary)
            result[key].clear()
            self.assertFalse(run.gate(result))
        result = deepcopy(summary)
        next(iter(result["scans"].values()))["96"].pop()
        self.assertFalse(run.gate(result))
        summary["accepted_faults"] = 1
        self.assertFalse(run.gate(summary))
