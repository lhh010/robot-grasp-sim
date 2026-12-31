import unittest

import numpy as np

from robot_grasp.so101 import square_calibration as s


class TestSquareCalibration(unittest.TestCase):
    def setUp(self):
        self.xy = np.array(list(s.positions()))
        self.loads = 100.*(np.abs(self.xy).max(1)<=36)

    def test_directions(self):
        for d in s.r.OFFSETS[8]:
            self.assertEqual(s.calibrate(self.xy,self.loads,d),[34.5]*4)

    def test_failed_corners(self):
        for i in range(80,88):
            for val in (50.,100-self.loads[i],np.nan):
                y = self.loads.copy()
                y[i] = val
                self.assertIsNone(s.calibrate(self.xy,y,(8,-8)))
        self.assertIsNone(s.calibrate(self.xy[:80],self.loads[:80],(8,8)))

    def test_four_edges_and_margin(self):
        for axis,sign in s.FACES:
            pt = np.zeros((1,2))
            pt[0,axis] = sign*31.5
            self.assertTrue(s.inside(pt,[34.5]*4,3))
            self.assertFalse(s.inside(pt,[34.5]*4,3.01))

    def test_uncertain_counts(self):
        z = s.counts([dict(args=[m,1.],pred=[None,True]) for m in (135,155)],"pred")
        self.assertEqual(z,dict(light=0,heavy=1,missing=2,inactive=0))
