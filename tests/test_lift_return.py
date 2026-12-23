import unittest
import numpy as np
from robot_grasp.so101 import lift_return as r

class LiftReturnTests(unittest.TestCase):
    def test_fraction(self):
        np.testing.assert_array_equal(r.fraction([0,1/3,1]),[0,0,1])
        self.assertAlmostEqual(float(r.fraction(2/3)),.5)
        self.assertTrue(np.all(np.diff(r.fraction(np.linspace(0,1,100)))>=0))
    def test_motion(self):
        s=r.kmetrics([[0,0,0],[.0001,0,.0001],[.0002,0,.0002]],np.array([1.,0.,0.]))
        self.assertAlmostEqual(s["peak_abs_mm_s"],50.)
        self.assertEqual(s["first_005cm_index"],1)
        self.assertIsNone(r.kmetrics([],np.array([1.,0.,0.])))
    def test_seed_gate(self):
        self.assertFalse(set(r.SEEDS["dev"])&set(r.SEEDS["holdout"]))
        self.assertFalse(set(r.SEEDS["dev"])&set(r.tc.SEEDS["dev"]))
        with self.assertRaisesRegex(ValueError,"incomplete"):r.summary([],"dev")
