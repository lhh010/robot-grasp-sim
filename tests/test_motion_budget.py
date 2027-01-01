import unittest
import numpy as np
from robot_grasp.so101 import motion_budget as m


class TestBudget(unittest.TestCase):
    def test_extreme_projection(self):
        d = np.array([-42.,23.])
        e = .5*np.sign(d)
        self.assertAlmostEqual(m.allowance(d,163,.5),163*((e-(-e))@d)/(d@d))
        self.assertEqual(m.allowance(d,163,0),0)

    def test_invalid(self):
        for delta in ([0,0],[1,np.nan],[0]):
            with self.assertRaises(ValueError):
                m.allowance(delta,163,.5)
