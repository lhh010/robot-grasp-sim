import unittest

import numpy as np

from robot_grasp.so101 import contour_retry as c


class RetryTests(unittest.TestCase):
    def view(self, yaw, x=0., fill=1.):
        return dict(center=np.array([x,0]),yaw=yaw,fill=fill)

    def test_square_symmetry(self):
        self.assertTrue(c.consistent([self.view(.1),self.view(-89.8),self.view(.2)]))
        self.assertFalse(c.consistent([self.view(.1),self.view(-88),self.view(.2)]))

    def test_shape_and_motion(self):
        a = self.view(0)
        for b in (None,self.view(0,.002),self.view(0,fill=.79)):
            self.assertFalse(c.consistent([a,b,a]))

    def test_history_recovery_keeps_width_limit(self):
        for i,x in enumerate(c.b.jobs("holdout")):
            if x[1]=="box" and x[4]==8870109 and x[5]==135:
                with np.load(f"experiments/width_boundary/holdout/{i:03}.npz") as z:
                    r=c.decide(z["frames"])
                self.assertEqual(r["status"],"candidate" if x[2]<60 else "width")
                if r["candidate"]:
                    self.assertLessEqual(r["candidate"]["requested_open_m"],c.b.CAP)

    def test_sampling(self):
        jobs=c.jobs("holdout")
        self.assertEqual(len(set(jobs)),128)
        self.assertEqual(len({x[4] for x in jobs}),16)
        self.assertFalse({x[4] for x in jobs} & {x[4] for x in c.jobs("dev")})
