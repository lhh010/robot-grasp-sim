import json
import unittest

import numpy as np

from robot_grasp.so101 import pad_attachment as a


class AttachmentTests(unittest.TestCase):
    def test_release_is_irreversible(self):
        self.assertEqual(a.tension(-.001,0,.00008,True),(0.,True))
        self.assertEqual(a.tension(.00009,0,.00008,True),(0.,False))
        self.assertEqual(a.tension(.00001,0,.00008,False),(0.,False))
        self.assertAlmostEqual(a.tension(.0005,0,.0008,True)[0],.2)

    def test_baseline(self):
        for job in a.jobs("dev")[:7]:
            if job[-1]=="free":
                np.testing.assert_array_equal(a.simulate(job)[:,:-3],a.lift_bench.simulate(job[:-1]))

    def test_fault_is_observation_only(self):
        raw = np.full((a.END,3),.06)
        changed = a.false_empty(raw)
        self.assertEqual(changed[a.PAUSE-1,0],0.)
        np.testing.assert_array_equal(raw[:a.lift_bench.UP],changed[:a.lift_bench.UP])
        np.testing.assert_array_equal(raw[:,1:],changed[:,1:])
        self.assertTrue((raw==.06).all())

    def test_archive(self):
        rows = [a.load(p) for p in sorted((a.ROOT/"dev").glob("*.xz"))]
        self.assertEqual(a.analyze(rows,"dev"),json.loads((a.ROOT/"dev/summary.json").read_bytes()))
        with self.assertRaisesRegex(ValueError,"gate failed"):
            a.guard(a.ROOT)
        with self.assertRaises(ValueError):
            a.analyze(rows[::-1],"dev")
        self.assertTrue(set(a.SEEDS["dev"]).isdisjoint(a.SEEDS["holdout"]))
