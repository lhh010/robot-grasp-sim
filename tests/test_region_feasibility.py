import math
import unittest
import numpy as np

from robot_grasp.so101 import region_feasibility as p


class RegionFeasibilityTests(unittest.TestCase):
    def test_region_monotonic(self):
        fits=[(0.,np.zeros(2),np.zeros(2))]
        pts=np.array([[0.,0.],[60.,0.]])
        self.assertFalse(p.region_inside(pts,fits,104))
        self.assertTrue(p.region_inside(pts,fits,130))
        self.assertTrue(p.region_inside(pts,fits,156))

    def test_region_missing(self):
        self.assertFalse(p.region_inside(None,[(0.,[0,0],[0,0])],156))
        self.assertFalse(p.region_inside(np.array([[0,0]]),None,156))
        self.assertFalse(p.region_inside(np.array([[float("nan"),0]]),[(0.,[0,0],[0,0])],156))

    def test_uncertain_pose_union(self):
        pts=np.array([[48.,0.],[0.,0.]])
        exact=[(0.,np.zeros(2),np.zeros(2))]
        self.assertTrue(p.region_inside(pts,exact,104))
        uncertain=exact+[(0.,np.array([-4.,0]),np.array([-4.,0]))]
        self.assertFalse(p.region_inside(pts,uncertain,104))

    def test_same_boundary_as_prior(self):
        rng=np.random.default_rng(995)
        fits=[(13.,[-2.,-1.],[0.,2.]),(13.25,[-2.,-1.],[0.,2.])]
        for _ in range(100):
            pts=rng.uniform(-60,60,(5,2))
            old=p.t.c.mask_for(pts,fits) is not None
            self.assertEqual(p.region_inside(pts,fits,104),old)

    def test_nominal_threshold(self):
        for d in p.BOUNDS.values():
            L=p.nominal_min_length(d)
            self.assertGreater(L,40.)
            for delta in (-.01,.01):
                n=L+delta
                result=p.upper_mass([163.,163.],np.array([[0.,0.],[n,0.]]),
                                    np.array([28/163*n,0.]),True,d)
                self.assertEqual(result["vote"],True if delta>0 else None)
        self.assertGreater(p.nominal_min_length(8.,math.sqrt(2)),p.nominal_min_length(8.))
        self.assertGreater(p.nominal_min_length(8.),156.)

    def test_rotation_ambiguity(self):
        delta=np.array([[0.,0.],[50.,0.]])
        cop=np.array([(8*50+155*6)/163,0])
        self.assertIs(p.a.solve([163.,163.],delta,cop,True)["protected"],True)
        self.assertIsNone(p.upper_mass([163.,163.],delta,cop,True,8.)["vote"])

    def test_guard_retained(self):
        delta=np.array([[0.,0.],[55.,0.]])
        for d in p.BOUNDS.values():
            for mass,inside in (([None,163.],True),([163.,163.],False)):
                self.assertIsNone(p.upper_mass(mass,delta,np.array([10.,0.]),inside,d)["vote"])
            self.assertIsNone(p.upper_mass([163.,163.],delta/10,np.array([1.,0.]),True,d)["vote"])

    def test_count_no_motion(self):
        row={"job":["dev","box",37,46,9941000,135,"gap",28,0,"limited"],
             "relative_mm":0.,"stable":True,"sizes":{str(n):{"inside":True,"lost":0,"moment":None,
                     "bounds":{k:{"vote":None} for k in p.BOUNDS}} for n in p.SIZES}}
        group=p.summary([row])["104"]["limited"]
        self.assertEqual(group["n"],1)
        self.assertEqual(group["usable40"],0)
        self.assertEqual(group["arbitrary"]["missing"],1)


if __name__=="__main__":
    unittest.main()
