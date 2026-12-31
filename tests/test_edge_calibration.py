import unittest
import numpy as np

from robot_grasp.so101 import edge_calibration as e


class TestCalibration(unittest.TestCase):
    def test_crossing(self):
        self.assertEqual(e.locate([0,4,8],[101,99,1]),3.5)
        for y in ([100,50,0],[100,80,0],[100,20,0],[0,0,0],[90,90,90],[0,90,0],[90,np.nan,0]):
            self.assertIsNone(e.locate([0,4,8],y))
        for x in ([0,0,4],[0,4,11],[0,4,np.inf],[0,4,1]):
            self.assertIsNone(e.locate(x,[90,90,0]))

    def test_fail_closed(self):
        for edge in (None,np.nan,np.inf,12):
            self.assertIsNone(e.decide(10,edge,True))
        self.assertTrue(e.decide(9,12,True))
        self.assertFalse(e.decide(9,12,False))
        self.assertIsNone(e.decide(9,12,None))
        self.assertIsNone(e.decide(None,12,True))

    def test_probe_quality(self):
        blank = np.full((320,320),e.v.CAM[2])
        for sl in (slice(0),slice(10),slice(145,175)):
            blank[sl,145:175] -= .02
            with self.assertRaises(ValueError):
                e.center(blank)
        blank[:10] = e.v.CAM[2]
        self.assertAlmostEqual(e.center(blank),0)

    def test_independent(self):
        self.assertEqual(len(set(e.jobs("holdout"))),240)
        self.assertEqual(len(set(e.jobs("dev"))),48)
        self.assertFalse(set(e.SEEDS["holdout"]) & set(e.b.SEEDS["holdout"]))
        with self.assertRaises(ValueError):
            e.analyze([], "holdout", [])

    def test_no_ground_truth(self):
        probe = [dict(center=i*4,loads=[100*(i<k) for k in (2,3,4)]) for i in range(6)]
        edges = e.calibrate(probe,7)
        self.assertTrue(all(4*i-1<=x<=4*i for i,x in enumerate(edges,1)))
        probe[3]["loads"] = [50]*3
        self.assertEqual(e.calibrate(probe,7),[None]*3)
