import unittest

import numpy as np

from robot_grasp.so101 import scale_boundary as b


class BoundaryTests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(set(b.jobs("dev"))),48)
        self.assertEqual(len(set(b.jobs("holdout"))),240)
        self.assertTrue(set(b.SEEDS["dev"]).isdisjoint(b.SEEDS["holdout"]))
        self.assertTrue(set(b.OBJECTS["dev"]).isdisjoint(b.OBJECTS["holdout"]))

    def test_boundary(self):
        self.assertTrue(b.guard(25,28,True,True)["primary"])
        for right in (25.01,None,float("nan")):
            self.assertIsNone(b.guard(right,28,True,True)["primary"])
        self.assertFalse(b.guard(25,28,True,False)["primary"])
        self.assertIsNone(b.guard(25,28,None,True)["primary"])

    def test_image(self):
        img = np.full((320,320),.26)
        self.assertIsNone(b.rightmost(img))
        img[150:170,150:170]=.22
        self.assertGreater(b.rightmost(img),0.)
        img[25,25]=np.nan
        self.assertIsNone(b.rightmost(img))

    def test_missing_rejected(self):
        result=b.evaluate(dict(args=b.jobs("dev")[0]),b.g.model())
        self.assertIsNone(result["28"]["stress"]["primary"])
