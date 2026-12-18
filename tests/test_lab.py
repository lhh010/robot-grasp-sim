"""Run with python -m unittest test_lab"""
import unittest



from robot_grasp.core.lab import Lab, LIMIT, load_policy, trials


class ManipulationTest(unittest.TestCase):
    def test_rotation(self):
        score = next(trials(Lab("rotate"), 1, 42))
        self.assertTrue(score["success"], score)
        self.assertGreater(score["tilt_deg"], 12)
        self.assertLess(score["angle_error_deg"], 6)

    def test_force_extremes_and_recovery(self):
        lab = Lab("fragile")
        weak, strong, normal = [next(trials(lab, 1, 42, target=f)) for f in (.05, .98, .55)]
        self.assertFalse(weak["bilateral_lift"])
        self.assertFalse(weak["success"])
        self.assertTrue(strong["broken"])
        self.assertFalse(strong["success"])
        self.assertTrue(normal["success"])
        self.assertLess(normal["peak_N"], LIMIT)

    def test_probe_before_decision(self):
        lab = Lab("adaptive", hard=True)
        fixed = next(trials(lab, 1, 123))
        model = load_policy()
        learned = next(trials(lab, 1, 123, model))
        self.assertAlmostEqual(fixed["slip_mm"], learned["slip_mm"])
        self.assertEqual(learned["target_N"], model["high"])
        self.assertTrue(learned["success"], learned)
        easy = next(trials(Lab("adaptive"), 1, 42, model))
        self.assertEqual(easy["target_N"], model["low"])


if __name__ == "__main__":
    unittest.main()

