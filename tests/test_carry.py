import unittest

import numpy as np

from robot_grasp.tactile.tactile import Carry, Start, load_feedback


class CarryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = Carry()
        cls.start = Start(cls.env, 31001, False)

    def test_isolated_effects_and_conserved_mass(self):
        e = self.env
        for scene in ("quiet", "shift", "pulse", "both"):
            e.scene = scene
            s = self.start.finish(e, None)
            self.assertAlmostEqual(sum(e.m.body_mass[e.cube:]), e.mass)
            self.assertEqual(len(s["trace"]), 30)
            self.assertEqual(s["peak_shift_mm"] > 3, scene in ("shift", "both"))
            self.assertEqual(any(row[-1] for row in s["trace"]), scene in ("pulse", "both"))
            self.assertFalse(e.d.xfrc_applied.any())
            self.assertEqual(len(set(row[1] for row in s["trace"])), 1)

    def test_zero_correction_matches_frozen_ppo(self):
        e = self.env
        e.scene = "both"
        old = self.start.finish(e, None)
        new = self.start.finish(e, lambda x: 0.)
        self.assertEqual(old["trace"], new["trace"])
        self.assertEqual(old["success"], new["success"])
        self.assertEqual(old["actions"], new["actions"])

    def test_feedback_replay(self):
        e = self.env
        e.scene = "both"
        result = self.start.finish(e, load_feedback())
        e.prepare(np.random.default_rng(self.start.seed))
        list(e.run())
        self.assertEqual(e.score, result)
        self.assertGreater(len(set(row[1] for row in result["trace"])), 1)
        self.assertTrue(all(.39 <= row[1] <= .79 for row in result["trace"]))


if __name__ == "__main__":
    unittest.main()
