import unittest

import numpy as np

from robot_grasp.robots import novel_support as n


class NovelSupportTests(unittest.TestCase):
    def test_projected_height(self):
        self.assertAlmostEqual(n.projected_half_height(n.TALL.half, np.eye(3)), .031)
        side = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        self.assertAlmostEqual(n.projected_half_height(n.TALL.half, side), .020)
        self.assertAlmostEqual(n.pose_metrics([.39,.13,.020], side, n.TALL, 0)["tilt_deg"], 90)
        self.assertAlmostEqual(n.pose_metrics([.39,.13,.020], side, n.CUBE, 0)["tilt_deg"], 0)

    def test_full_dwell_and_released(self):
        row = dict(tilt_deg=0., clearance_m=0., support_N=.49, jaw_N=0.,
                   root_z_m=.031, error_m=0., speed_m_s=0., omega_rad_s=0.)
        self.assertTrue(n.placement([row]*50, True))
        self.assertFalse(n.placement([row]*50, False))
        self.assertFalse(n.placement([row]*49, True))
        self.assertFalse(n.legacy_placement(row, True))
        for k, v in (("support_N", .05), ("jaw_N", .01), ("clearance_m", -.00101),
                     ("tilt_deg", 15.1), ("error_m", .035), ("speed_m_s", .03),
                     ("omega_rad_s", .15), ("root_z_m", float("nan"))):
            self.assertFalse(n.placement([row]*49+[dict(row, **{k:v})], True), k)

    def test_controls(self):
        for c in n.CASES:
            r = n.fixture_control(5871000, c)
            self.assertEqual(r["new"], c in n.CASES[:2], c)
            self.assertGreater(r["initial"]["clearance_m"], .00199)
            if c == "tall_side":
                self.assertGreater(r["rows"][-1]["support_N"], .05)
                self.assertTrue(r["old"])
            if c == "tall_upright":
                self.assertFalse(r["old"])
                self.assertAlmostEqual(r["mass_kg"], .05)
                np.testing.assert_allclose(r["inertia_kg_m2"],
                    [.05/3*(.020**2+.031**2), .05/3*(.016**2+.031**2), .05/3*(.016**2+.020**2)])

    def test_cross_arm_parity(self):
        for a in n.ARMS:
            r = n.paired(5871000, a)
            self.assertTrue(r["parity"], a)

    def test_split(self):
        self.assertEqual(len(n.HOLDOUT), 12)
        self.assertFalse(set(n.DEV) & set(n.HOLDOUT))


if __name__ == "__main__":
    unittest.main()
