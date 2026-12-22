import unittest
import numpy as np
from types import SimpleNamespace
from robot_grasp.so101 import pick_height as p

class PickHeightTests(unittest.TestCase):
    def test_stock_interpolation_ends_and_stops(self):
        q=p.interpolate([np.array([0.]),np.array([1.]),np.array([2.])],101)
        np.testing.assert_array_equal(q[[0,-1],0],[0.,2.])
        self.assertAlmostEqual(q[50,0],1.)

    def test_stage_exact_junction(self):
        probe=SimpleNamespace(arm=SimpleNamespace(solve=lambda pt,heading,q:np.array([pt[2]])))
        path,gap=p.stage(probe,np.array([.159]),(0,0,.159),(0,0,.022),0,11,np.array([.0221]))
        self.assertAlmostEqual(gap,.0001)
        np.testing.assert_array_equal(path[-1],[.0221])
        with self.assertRaisesRegex(ValueError,"branch mismatch"):
            p.stage(probe,np.array([.159]),(0,0,.159),(0,0,.022),0,11,np.array([.03]))

    def test_fixed_single_delta_and_preserved_phases(self):
        self.assertEqual(p.DELTA,-.002)
        self.assertEqual(set(p.UNCHANGED),{"approach","carry","place","release","retreat"})
        self.assertFalse(set(p.SEEDS["dev"])&set(p.SEEDS["holdout"]))
        self.assertEqual(len(p.SEEDS["holdout"]),12)

    def test_missing_cohort(self):
        with self.assertRaises(ValueError):p.summary([],"holdout")

if __name__=="__main__":unittest.main()
