import unittest
from itertools import product
import numpy as np
from robot_grasp.so101 import weighing_area as s


class WeighingAreaTests(unittest.TestCase):
    def test_rotated_gap(self):
        self.assertEqual(s.gap([0,0],(0,0,0),72),36)
        a=np.deg2rad(27)
        p=37*np.array([np.cos(a),np.sin(a)])
        self.assertAlmostEqual(s.gap(p,(0,0,27),72),-1)

    def test_bound_every_pose_corner(self):
        points=np.array(list(product(range(-50,51,5),repeat=2)))
        observed=(8,-10,27)
        for dx,dy,da in product((-1,1),(-1,1),(-1.5,1.5)):
            actual=np.array(observed)+[dx,dy,da]
            for size in s.SIZES:
                self.assertLessEqual(s.guaranteed_gap(points,observed,size),
                                     np.min(s.gap(points,actual,size))+1e-10)

    def test_bound_monotone_in_size(self):
        points=np.array([[-25.,-25.],[25.,25.]])
        a=[s.guaranteed_gap(points,(8,10,27),k) for k in s.SIZES]
        self.assertAlmostEqual(a[1]-a[0],8.)
        self.assertAlmostEqual(a[2]-a[1],8.)

    def test_margin_not_reduced(self):
        points=np.array([[32.,0.]])
        self.assertIs(s.vote(True,points,(0,0,0),72,bounded=False),True)
        self.assertIsNone(s.vote(True,points,(0,0,0),72))
        self.assertIs(s.vote(True,points,(0,0,0),88),True)

    def test_invalid_certificate(self):
        self.assertIsNone(s.vote(True,np.zeros((1,2)),(0,0,0),104,calibration_valid=False))
        self.assertIsNone(s.vote(None,np.zeros((1,2)),(0,0,0),104))
        self.assertIsNone(s.vote(True,None,(0,0,0),104))

    def test_invalid_inputs(self):
        for points in (np.empty((0,2)),np.array([[float("nan"),0.]]),np.zeros((1,3))):
            self.assertIsNone(s.guaranteed_gap(points,(0,0,0),72))
        self.assertIsNone(s.guaranteed_gap(np.zeros((1,2)),(0,0,0),-1))

    def test_contact_integral(self):
        x,y=s.v.CAM[:2]
        rows=[[[x,y,100],[x,y,-5],[x+.045,y,20]]]*10
        packed=s.pack(rows)
        self.assertEqual(s.integrate(packed,(0,0,0),72),[95.])
        self.assertEqual(s.integrate(packed,(0,0,0),104),[115.])

    def test_empty_steps_and_incomplete(self):
        self.assertEqual(s.integrate(s.pack([[]]*10),(0,0,0),72),[0.])
        with self.assertRaises(ValueError):
            s.pack([[]])
        with self.assertRaises(ValueError):
            s.pack([[[float("nan"),0,1]]]*10)

    def test_observation_not_ground_truth(self):
        for pose in s.POSES:
            o,w=s.device(9831000,pose)
            self.assertTrue(np.all(np.abs(np.array(o)-pose)<=[1,1,1.5]))
            self.assertTrue(np.allclose(np.abs(np.array(w)-pose),[8,8,6]))

    def test_independent_cohorts(self):
        self.assertFalse(set(s.SEEDS["dev"])&set(s.SEEDS["holdout"]))
        self.assertEqual(len(s.POSES),16)
        self.assertEqual(len(s.jobs("dev")),24)
        self.assertEqual(len(s.jobs("holdout")),60)


if __name__=="__main__":
    unittest.main()
