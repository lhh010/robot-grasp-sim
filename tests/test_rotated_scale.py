import unittest
import numpy as np
from robot_grasp.so101 import rotated_scale as s


class RotatedScaleTests(unittest.TestCase):
    def test_pose_and_independent_offsets(self):
        self.assertEqual(len(s.POSES),8)
        self.assertEqual(len(set(s.POSES)),8)
        self.assertTrue(all(s.actual_gap([x,y],(x,y,t))==36 for x,y,t in s.POSES))

    def test_signed_rotation(self):
        a=np.deg2rad(20)
        p=np.array([np.cos(a),np.sin(a)])*37
        self.assertAlmostEqual(s.actual_gap(p,(0,0,20)),-1)
        self.assertGreater(s.actual_gap(p,(0,0,-20)),0)

    def test_empty_contact(self):
        self.assertEqual(s.integrate([[]]*10,(0,0,0)),[0])

    def test_signed_force_integration(self):
        x,y=s.v.CAM[:2]
        rows=[[[x,y,100],[x,y,-5],[x+.1,y,90]]]*10
        self.assertEqual(s.integrate(rows,(0,0,20)),[95])

    def test_incomplete_or_invalid_rejected(self):
        with self.assertRaises(ValueError):
            s.integrate([[]],(0,0,0))
        with self.assertRaises(ValueError):
            s.integrate([[[0,0,float("nan")]]]*10,(0,0,0))

    def test_crossing(self):
        self.assertEqual(s.crossing(np.array([1,3,5,7]),np.array([99,99,1,1])),4)
        for y in ([99,1,99,1],[99,50,1,1],[99,99,99,99],[0,0,0,0]):
            self.assertIsNone(s.crossing(np.array([1,3,5,7]),np.array(y)))

    def test_geometry(self):
        xy=np.array(list(s.positions()))
        pose=(7,-7,20)
        w=(s.actual_gap(xy,pose)>=0)*100.
        lines=s.fit(xy,w)
        self.assertIsNotNone(lines)
        self.assertIsNotNone(s.verify_corners(xy,w,lines))
        self.assertIsNotNone(s.fit(xy,w,True))
        # At a point satisfying the 3mm fitted margin, no true boundary violation.
        grid=np.array([(x,y) for x in range(-50,51) for y in range(-50,51)])
        mask=s.fitted_gap(grid,lines)>=3
        self.assertTrue(np.all(s.actual_gap(grid[mask],pose)>=0))

    def test_corner_failure(self):
        xy=np.array(list(s.positions()))
        w=(s.actual_gap(xy,(7,-7,20))>=0)*100.
        z=s.fit(xy,w)
        self.assertIsNotNone(z)
        w[s.EDGE_READS]=50
        self.assertIsNone(s.verify_corners(xy,w,z))
        w[s.EDGE_READS]=float("nan")
        self.assertIsNone(s.verify_corners(xy,w,z))

    def test_no_truth_in_fit_interface(self):
        xy=np.array(list(s.positions()))
        w=(s.actual_gap(xy,(0,0,0))>=0)*100.
        a=s.fit(xy,w)
        self.assertIsNotNone(a)
        self.assertTrue(np.min(s.fitted_gap([[0,0]],a))>=35)
        self.assertIsNone(s.fit(xy[:-1],w[:-1]))

    def test_independent_seed_cohorts(self):
        self.assertFalse(set(s.SEEDS["dev"])&set(s.SEEDS["holdout"]))
        self.assertEqual(len(s.jobs("dev")),24)
        self.assertEqual(len(s.jobs("holdout")),80)


if __name__=="__main__":
    unittest.main()
