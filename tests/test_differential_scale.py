import unittest
import numpy as np
from robot_grasp.so101 import differential_scale as d


class TestDifference(unittest.TestCase):
    def test_difference(self):
        self.assertTrue(d.difference(20.,155.))
        self.assertFalse(d.difference(20.,161.))
        self.assertFalse(d.difference(20.,175.))
        self.assertIsNone(d.difference(None,155.))
        self.assertIsNone(d.difference(20.,np.nan))

    def test_witness(self):
        pre = np.full((320,320),d.v.CAM[2])
        pre[150:170,200:230] -= .016
        after = pre.copy()
        after[130:190,130:190] -= .045
        self.assertTrue(d.witness(pre,after)["valid"])
        after[150:170,200:230] += .016
        self.assertFalse(d.witness(pre,after)["valid"])
        after[150:170,260:290] -= .016
        self.assertFalse(d.witness(pre,after)["valid"])

    def test_missing_neighbor(self):
        row = d.simulate(("dev","box",33,43,9899000,155,"removed"))
        witness = d.witness(*[d.s.w.codec.decode(row[k]) for k in ("before","depth")])
        self.assertFalse(witness["valid"])
        self.assertEqual(len(row["prior"]),800)

    def test_independent(self):
        self.assertEqual(len(set(d.jobs("dev"))),96)
        self.assertEqual(len(set(d.jobs("holdout"))),480)
        with self.assertRaises(ValueError):
            d.analyze([], "dev", [])
