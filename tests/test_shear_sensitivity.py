import json
import lzma
import unittest

import numpy as np

from robot_grasp.so101 import shear_sensitivity as a


class SensitivityTests(unittest.TestCase):
    def test_default_motion(self):
        for job in a.probe.jobs("dev")[:3]:
            self.assertEqual(a.simulate((*job,0))["trace"],a.probe.simulate(job)["trace"])

    def test_boundary(self):
        z = np.zeros((a.STEPS,6))
        z[:,3:] = .01
        z[-a.probe.WINDOW:,1:3] = [.003,.0025]
        self.assertTrue(a.integer_vote(z))
        z[-a.probe.WINDOW:,2] -= .00005
        self.assertFalse(a.integer_vote(z))

    def test_pairs(self):
        self.assertEqual(len(a.jobs("dev")),72)
        self.assertEqual(len(a.jobs("holdout")),540)
        self.assertTrue(set(a.SEEDS["dev"]).isdisjoint(a.SEEDS["holdout"]))
        self.assertTrue(set(a.ITEMS["dev"]).isdisjoint(a.ITEMS["holdout"]))

    def test_archive(self):
        rows = [json.loads(lzma.decompress(p.read_bytes()))
                for p in sorted((a.ROOT/"dev").glob("*.xz"))]
        result = a.analyze(rows,"dev")
        self.assertEqual(result,json.loads((a.ROOT/"dev/summary.json").read_bytes()))
        with self.assertRaises(ValueError):
            a.analyze(rows[::-1],"dev")
        if not result["passed"]:
            with self.assertRaisesRegex(ValueError,"gate failed"):
                a.guard(a.ROOT)
