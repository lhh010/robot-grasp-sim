import unittest
import numpy as np
from robot_grasp.so101 import contour_cells as c


class TestContour(unittest.TestCase):
    def test_frame_and_contacts(self):
        frame = np.full((320,320),c.v.CAM[2],dtype="<f4")
        frame[145:175,145:175] -= .04
        row = dict(args=c.jobs("dev")[0],touching=0,contacts=[[]]*800,
                   depth=c.s.w.codec.encode(frame))
        device = dict(origin=[0,0],angle=0,results=dict(calibrated=c.g.exact([0,0],0)))
        self.assertGreater(c.evaluate(row,device)["contour"]["cells"],0)

    def test_corners(self):
        pts = np.array([[0,20],[20,0],[-20,0],[0,-20]])
        fits = c.g.exact([0,0],0)
        a = c.mask_for(pts,fits,True)
        b = c.mask_for(pts,fits,True,True)
        self.assertTrue((a<=b).all())
        self.assertLess(a.sum(),b.sum())
        self.assertTrue(a[8,8])

    def test_coverage(self):
        rng = np.random.default_rng(5)
        for _ in range(25):
            t = rng.uniform(-.25,.25)
            pts = rng.uniform(-20,20,(60,2))
            oracle = c.mask_for(pts,c.g.exact(rng.uniform(-1,1,2),t),True)
            actual = c.mask_for(pts,[[0,[-2,-2],[2,2]]])
            self.assertTrue((oracle<=actual).all())

    def test_failed(self):
        self.assertIsNone(c.mask_for(np.zeros((2,2)),None))
        self.assertIsNone(c.mask_for(None,c.g.exact([0,0],0)))
        self.assertIsNone(c.mask_for(np.array([[51,1]]),c.g.exact([0,0],0)))
        self.assertEqual(len(set(c.jobs("holdout"))),360)
