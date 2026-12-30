import unittest

import numpy as np

from robot_grasp.so101 import tactile_drive as t


class TactileDriveTests(unittest.TestCase):
    def test_design(self):
        rows = t.jobs("holdout")
        self.assertEqual(len(set(rows)), 120)
        self.assertEqual(len(set(x[1:5] for x in rows)), 60)
        self.assertEqual(len(set(x[4] for x in rows)), 12)
        self.assertTrue(set(t.SEEDS["dev"]).isdisjoint(t.SEEDS["holdout"]))

    def test_causal_cutoff(self):
        channel = ([True]*3, np.zeros((3,2)), np.zeros(3))
        trace = [[i, "close", 1., .5, 0., 42.] for i in (60,70,80)]
        self.assertIsNone(t.features(trace, 99, channel))
        trace.append([90, "close", 100., 200., 0., 1.])
        self.assertEqual(t.features(trace, 100, channel), [42., 0., .5, 0., 1., 0.])
        channel[0][0] = False
        self.assertIsNone(t.features(trace, 100, channel))

    def test_unanimity(self):
        f = [0.]*6
        model = dict(rows=[f]*15, labels=[[True]*3 for _ in range(15)], scale=[1.]*6)
        self.assertEqual(t.select(model, f, 0), "guard")
        model["labels"][0][0] = False
        self.assertEqual(t.select(model, f, 2), "drive90")
        model["labels"][1][1] = False
        self.assertEqual(t.select(model, f, 0), "drive95")
        self.assertEqual(t.select(model, None, 0), "drive95")

    def test_force_only_ignores_gap(self):
        model = dict(rows=[[0.]*6]*15+[[9.,0.,0.,0.,0.,0.]],
                     labels=[[True]*3]*15+[[False]*3], scale=[1.]*6)
        f = model["rows"][-1]
        self.assertEqual(t.select(model, f, 2), "guard")
        self.assertEqual(t.select(model, f, 0), "drive95")
