import unittest
import numpy as np
from robot_grasp.so101 import relative_motion as a


class TestMotion(unittest.TestCase):
    def test_fraction(self):
        delta = np.array([[0.,0.],[-60.,10.]])
        for mass,n in ((135,28),(155,8)):
            z = a.solve([163,163],delta,n/163*delta[1],True)
            self.assertAlmostEqual(z["estimate"],mass)
            self.assertEqual(z["protected"],mass<145)
            self.assertIsNone(a.solve([163,163],delta,n/163*delta[1],False)["protected"])

    def test_failure(self):
        for change,key in (([0,4],"short"),([4,60],"drag"),([0,60],"mass")):
            delta = np.array([[x,0] for x in change])
            self.assertEqual(a.solve([163,150],delta,np.zeros(2),True)["reason"],key)

    def test_cohort(self):
        self.assertEqual(len(set(a.jobs("dev"))),72)
        self.assertEqual(len(set(a.jobs("holdout"))),384)
        with self.assertRaises(ValueError):
            a.analyze([], "dev", [])
