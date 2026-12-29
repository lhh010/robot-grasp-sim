import unittest

import numpy as np

from robot_grasp.so101 import bilateral_confirm as c


class BilateralConfirmTests(unittest.TestCase):
    def detect(self, prev=(.1,.2), phase="place", keep=True, end=31, source=1):
        trace = [[source,phase,*prev],[11,"place",3,4],[21,"place",3,5]]
        return c.checked(trace,[keep,True,True],np.zeros((3,2)),end)

    def test_only_immediate_low_vetoes(self):
        self.assertIsNone(self.detect())
        self.assertEqual(self.detect(end=41),42)
        self.assertEqual(self.detect(prev=(.25,0)),32)
        self.assertEqual(self.detect(prev=(.1,1)),32)

    def test_no_unobserved_veto(self):
        self.assertEqual(self.detect(keep=False),32)
        self.assertEqual(self.detect(phase="carry"),32)
        self.assertEqual(self.detect(source=0),32)
        self.assertIsNone(self.detect(keep=False,end=30))

    def test_noise_is_applied_to_both_packets(self):
        trace = [[1,"place",0,0],[11,"place",3,3]]
        noise = np.array([[.5,0],[0,-1.]])
        self.assertIsNone(c.checked(trace,[True,True],noise,31))
        noise[1,1] = -.5
        self.assertEqual(c.checked(trace,[True,True],noise,31),32)

    def test_disjoint_seeds(self):
        self.assertEqual(len(set(c.jobs("holdout"))),120)
        self.assertFalse(set(c.SEEDS["dev"]) & set(c.SEEDS["holdout"]))
        for version in (c.w,c.w.b,c.w.d):
            self.assertFalse(set(c.SEEDS["holdout"]) & set(version.SEEDS["holdout"]))
