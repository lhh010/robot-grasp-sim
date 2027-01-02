import json
import unittest
from unittest.mock import patch

import numpy as np

from robot_grasp.so101 import residual_lift as a


class LiftTests(unittest.TestCase):
    def test_cohort(self):
        self.assertFalse(set(a.SEEDS["dev"]) & set(a.SEEDS["holdout"]))
        self.assertFalse(set(a.ITEMS["dev"]) & set(a.ITEMS["holdout"]))
        self.assertEqual(len(a.jobs("holdout")),180)

    def test_decisions(self):
        z = np.zeros((a.END,3))
        z[:a.PRE,0] = .100*9.81
        z[a.PRE:,1:] = .95
        for value,expected in ((0,True),(.0025,True),(.003,False),(.006,False)):
            z[a.PRE:,0] = value*9.81
            self.assertEqual(a.decision(z,"nominal")["admit"],expected)
        z[:,1:] = 0
        self.assertFalse(a.decision(z,"nominal")["valid"])
        self.assertFalse(a.decision(z,"missing")["admit"])

    def test_physical_lift(self):
        for job in a.jobs("dev")[:3]:
            z = a.simulate(job)
            result = a.evaluate(job,z)
            self.assertTrue(result["physical"])
            self.assertEqual(result["nominal"]["admit"],not job[-1])
            self.assertGreater(z[a.PAUSE-1,7]-z[a.PRE-1,7],.0015)
            self.assertLess(z[-1,1:3].max(),.001)

    def test_archive(self):
        a.guard(a.ROOT)
        rows = [a.load(p) for p in sorted((a.ROOT/"dev").glob("*.xz"))]
        self.assertEqual(a.analyze(rows,"dev"),json.loads((a.ROOT/"dev/summary.json").read_bytes()))
        with self.assertRaises(ValueError):
            a.analyze(rows[::-1],"dev")
        with patch.object(a,"manifest",return_value={}):
            with self.assertRaises(ValueError):
                a.guard(a.ROOT)
