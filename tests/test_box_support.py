import json
from itertools import product
from pathlib import Path
import unittest

import numpy as np

from experiments.box_support import bench, run
from robot_grasp.so101 import box_support, probe_intervals, region_trials, table_scale


def plate(width):
    return lambda x, y: (x, y, 100. if max(abs(x), abs(y)) <= width/2 else 0.)


class SupportTests(unittest.TestCase):
    def test_nominal_width_does_not_enlarge_a_dead_band(self):
        self.assertIsNone(box_support.calibrate((0, 0), plate(72)))
        self.assertIsNone(box_support.calibrate((0, 0), plate(90)))
        self.assertIsNotNone(box_support.calibrate((0, 0), plate(96)))
        for width in (-1., 0., 12., float("nan"), [48.]):
            self.assertIsNone(probe_intervals.calibrate((0, 0), plate(96), half_mm=width))

    def test_all_directions_are_conservative_with_shared_bias(self):
        for center, bias in product(region_trials.OFFSETS, (-.65, .65)):
            def observe(x, y):
                return x+bias, y+bias, plate(96)(x, y)[2]

            region = box_support.calibrate(center, observe)
            self.assertIsNotNone(region)
            self.assertLessEqual(np.max(np.abs(region)), 48. + 1e-12)
            self.assertTrue(np.all(np.diff(region, axis=0) >= box_support.MIN_SPAN_MM))

    def test_integration_keeps_empty_steps_and_ignores_off_plate_load(self):
        x, y = bench.base.vision.CAM[:2]
        contacts = [[[x, y, 30.], [x+.046, y, 40.], [x, y-.049, 100.]]] * 5 + [[]] * 5
        packed = bench.area.pack(contacts)
        for width, expected in ((72, 15), (88, 15), (96, 35)):
            self.assertEqual(bench.area.integrate(packed, bench.POSE, width), [expected])

    def test_noise_and_arrival_parity_for_first_conversion(self):
        args = list(bench.jobs("dev")[4])
        scale = [135.] * 80
        packets, _ = table_scale.sample(dict(args=args, scale=scale), "stress")
        for correlated in (True, False):
            repeated = bench.conversions(args, scale, "stress", packets, correlated=correlated)
            self.assertEqual([(s, a, v[0]) for s, a, v in repeated], packets)
            args[-2] = 155
            other = bench.conversions(args, scale, "stress", packets, correlated=correlated)
            np.testing.assert_array_equal([v for _, _, v in repeated], [v for _, _, v in other])

    def test_failure_in_development_prevents_arm_holdout(self):
        summary = json.loads((run.ROOT / "dev/summary.json").read_bytes())
        self.assertFalse(run.gate(summary))
        self.assertEqual(summary["physics"]["alarm"], 1)
        with self.assertRaisesRegex(ValueError, "development gate"):
            run.check_dev(run.ROOT)
        with self.assertRaisesRegex(ValueError, "cohort"):
            run.analyze(Path("."), [], "dev")

    def test_public_screen_replays_real_large_boxes_at_threshold(self):
        folder = run.ROOT / "dev"
        scans = json.loads((folder / "summary.json").read_bytes())["scans"]
        cases = region_trials.read_xz(folder / "cases.json.xz")
        for row, case in zip(region_trials.read_xz(folder / "004.xz"), cases[4:8], strict=True):
            args = row["args"]
            depth = region_trials.edge_independent.decode(row["depth"])
            scale = bench.area.integrate(bench.area.pack(row["contacts"]), bench.POSE, 96)
            packets, calib = table_scale.sample(dict(args=args, scale=scale), "stress")
            burst = bench.conversions(args, scale, "stress", packets)
            votes = [box_support.decide(depth, burst, calib, 800, s["region"])
                     for s in scans[str(args[4])]["96"][-4:]]
            self.assertEqual(votes, case["stress"]["votes"]["burst_8"])
            self.assertEqual(votes, [args[-2] < 145] * 4)
            for bad in (None, ((-36, -36), (36, 36)), ((-49, -49), (49, 49))):
                self.assertIsNone(box_support.decide(depth, burst, calib, 800, bad))
