import json
import lzma
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from robot_grasp.so101 import scale_region as r
from robot_grasp.vision import novel_depth_proposals as vision


class ScaleRegionTests(unittest.TestCase):
    def test_disjoint_paired_cohorts(self):
        self.assertTrue(set(r.SEEDS["dev"]).isdisjoint(r.SEEDS["holdout"]))
        self.assertTrue(set(r.OBJECTS["dev"]).isdisjoint(r.OBJECTS["holdout"]))
        for split, n in (("dev", 24), ("holdout", 120)):
            jobs = r.jobs(split)
            self.assertEqual(len(jobs), n)
            self.assertEqual(set(jobs), {
                (split, *obj, seed, mass, 1.) for seed in r.SEEDS[split]
                for obj in r.OBJECTS[split] for mass in (135, 155)
            })

    def test_bounds_include_low_foreground_at_its_own_depth(self):
        depth = np.full((vision.PIXELS,) * 2, vision.CAM[2])
        depth[150:160, 150:165] = .21
        depth[200, 240] = .25  # Low, disconnected foreground extends right and down.
        depth[220, 260] = .257  # Only 3 mm above the table.
        depth[0, 0] = np.nan  # Outside the ROI.
        expected = np.array(vision.CAM[:2]) + np.array([
            [-9.5 * .21, -40.5 * .25], [80.5 * .25, 9.5 * .21]
        ]) / vision.FOCAL
        np.testing.assert_allclose(r.bounds(depth), expected)

    def test_invalid_or_insufficient_depth_abstains(self):
        depth = np.full((vision.PIXELS,) * 2, vision.CAM[2])
        depth[150:160, 150:165] = .21
        depth[150, 150] = vision.CAM[2]
        self.assertIsNone(r.bounds(depth))  # 149 pixels
        depth[150, 150] = .21
        self.assertIsNotNone(r.bounds(depth))
        for row, value in ((50, np.nan), (50, 0.), (50, .15), (vision.ROI, .21)):
            invalid = depth.copy()
            invalid[row, 150] = value
            self.assertIsNone(r.bounds(invalid))
        self.assertIsNone(r.clearance(None, (0, 0)))

    def test_offsets_move_the_region_not_the_object(self):
        for axis in (0, 1):
            for sign in (-1, 1):
                box = np.array([[-10., -10.], [10., 10.]])
                box[int(sign > 0), axis] = sign * 35.
                box = np.array(vision.CAM[:2]) + box / 1000
                offset = [0, 0]
                offset[axis] = sign * 2
                self.assertAlmostEqual(r.clearance(box, offset), 3.)
                offset[axis] *= -1
                self.assertAlmostEqual(r.clearance(box, offset), -1.)

    def test_margin_is_inclusive_and_never_replaces_a_missing_vote(self):
        for margin in (0., 3.):
            for light in (True, False, None):
                self.assertIs(r.screen(light, margin, margin), light)
                self.assertIsNone(r.screen(light, margin - .001, margin))
                self.assertIsNone(r.screen(light, None, margin))

    def test_registration_envelope_counts_each_object_once(self):
        self.assertTrue(r.envelope([True] * 4, 135))
        self.assertFalse(r.envelope([None, True, True, True], 135))
        self.assertFalse(r.envelope([True, True, False, True], 135))
        self.assertTrue(r.envelope([None, False, True, None], 155))
        self.assertFalse(r.envelope([False, None, None, False], 155))

    def test_gate_requires_coverage_safety_and_positive_control(self):
        physics = dict(strict=24, collision=0)
        totals = {stream: {key: dict(light=3, heavy_as_light=0, missing=0)
                           for key in ("full", "local", "guard_0", "guard_2", "guard_8")}
                  for stream in ("nominal", "stress")}
        totals["stress"]["local"]["heavy_as_light"] = 1
        totals["stress"]["guard_8"]["heavy_as_light"] = 1  # Diagnostic only.
        self.assertTrue(r.gate(24, physics, totals))
        self.assertFalse(r.gate(24, dict(physics, strict=23), totals))
        self.assertFalse(r.gate(24, dict(physics, collision=1), totals))
        for stream in totals.values():
            for key in ("full", "guard_0", "guard_2"):
                stream[key]["heavy_as_light"] = 1
                self.assertFalse(r.gate(24, physics, totals))
                stream[key]["heavy_as_light"] = 0
            for key in ("guard_0", "guard_2"):
                stream[key]["light"] = 2
                self.assertFalse(r.gate(24, physics, totals))
                stream[key]["light"] = 3
        totals["stress"]["guard_8"]["heavy_as_light"] = 0
        totals["stress"]["local"]["heavy_as_light"] = 0
        self.assertFalse(r.gate(24, physics, totals))

    def test_registered_corner_and_contact_integrity(self):
        row = json.loads(lzma.decompress((r.ROOT / "dev/014.xz").read_bytes()))[1]
        z = r.evaluate(row)
        self.assertAlmostEqual(z["excluded_g"], 38.75, places=5)
        self.assertIs(z["stress"]["full"]["light"], False)
        self.assertIs(z["stress"]["local"]["light"], True)
        self.assertEqual(z["stress"]["edge_2"], [None, True, None, None])
        self.assertEqual(z["stress"]["guard_2"], [None] * 4)
        # The same heavy object can be missed in one direction and rejected in another.
        counts = r.stats([z], "stress")
        self.assertEqual(counts["edge_2"]["heavy_as_light"], 1)
        self.assertEqual(counts["edge_2"]["missing"], 1)
        self.assertEqual(counts["guard_2"]["blocked"], 1)
        row["contacts"][399][0][2] += 1.
        with self.assertRaisesRegex(ValueError, "contact record"):
            r.evaluate(row)

    def test_holdout_denied_before_simulation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "dev").mkdir()
            r.write_json(root / "dev/summary.json", dict(passed=False))
            with self.assertRaisesRegex(ValueError, "development gate"):
                r.collect(root, "holdout", 1)
            self.assertFalse((root / "holdout").exists())
