import unittest

from robot_grasp.so101 import surface_drive as s


class SurfaceDriveTests(unittest.TestCase):
    def test_design(self):
        jobs = s.jobs("holdout")
        self.assertEqual(len(set(jobs)), 72)
        self.assertEqual(len({x[1:4] for x in jobs}), 6)
        seeds = {x[4] for x in jobs}
        self.assertEqual(len(seeds), 12)
        self.assertTrue(seeds.isdisjoint(s.SEEDS["dev"]))
        self.assertTrue(seeds.isdisjoint(s.d.SEEDS["holdout"]))

    def test_required_contacts(self):
        run = dict(contacts=dict(box_desk=3, box_finger=2), mixed=dict(box_desk=1.6, box_finger=1.15))
        s.verify_surface(run, 1.15)
        with self.assertRaisesRegex(ValueError, "contact friction"):
            s.verify_surface(run, 1.)
        run["contacts"]["box_finger"] = 0
        with self.assertRaisesRegex(ValueError, "contact friction"):
            s.verify_surface(run, 1.15)

    def test_perception_mismatch(self):
        with self.assertRaisesRegex(ValueError, "vision mismatch"):
            s.case(dict(original=dict(decision=1), rough=dict(decision=2)), ())

    def test_missing_pair(self):
        with self.assertRaises(ValueError):
            s.analyze([], s.jobs("dev"))
