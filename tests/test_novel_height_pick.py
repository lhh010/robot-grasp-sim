import unittest
import numpy as np
from robot_grasp.robots import novel_height_pick as n


class NovelHeightTests(unittest.TestCase):
    def test_relative_lift(self):
        for z in (.009,.030):
            self.assertTrue(n.lift_sample(z,z+.10,[.2,.2],0.))
            self.assertFalse(n.lift_sample(z,z+.05,[.2,.2],0.))
            self.assertFalse(n.lift_sample(z,z+.10,[0,.2],0.))
            self.assertFalse(n.lift_sample(z,z+.10,[.2,.2],.4))

    def test_release_independent_of_opening(self):
        # 40mm box with 45mm actual opening and 2.5mm each side.
        self.assertTrue(n.separated(.0025,0.))
        self.assertFalse(n.separated(.0025,.2))
        self.assertFalse(n.separated(0.,0.))

    def test_floor_and_overlap(self):
        for arm in n.pre.ROBOTS:
            e=n.Trial(arm,n.fixtures("dev")[0])
            e.reset_observation(dict(qpos=[.39,-.12,.009,1,0,0,0],qvel=[0]*6))
            h=n.height_for(arm,dict(tcp_z_guess_m=.009),"floor")
            self.assertEqual(h,n.FLOOR[arm])
            self.assertGreaterEqual(min(e.overlaps(.018,h)),.005)

    def test_split(self):
        dev=set(n.DIMS["dev"])
        hold=set(n.DIMS["holdout"])
        old=set(n.pre.DIMS["dev"]+n.pre.DIMS["holdout"])
        self.assertFalse(dev&hold or (dev|hold)&old or set(n.DEV)&set(n.HOLDOUT))


if __name__=="__main__":
    unittest.main()
