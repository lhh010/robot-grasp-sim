import unittest

import numpy as np

from robot_grasp.household.mug_grasp_samples import (CANDIDATES, PARTS, PICK_BIAS, TARGETED, LoggedMug,
                               region, summarize, to_pose)


class MugSamplesTest(unittest.TestCase):
    def test_label_follows_actual_contact(self):
        self.assertEqual(region("c_mug_handle_0",.030,1.),"handle")
        self.assertEqual(region("c_mug_wall_0",.015,1.),"rim")
        self.assertEqual(region("c_mug_wall_0",.015,1.09),"body")
        self.assertEqual(region("c_cube_geom",.020,1.),"body")

    def test_projected_pose_and_wrist_compensation(self):
        t=np.deg2rad(30)
        R=np.array([[np.cos(t),-np.sin(t),0.],[np.sin(t),np.cos(t),0.],[0.,0.,1.]])
        center=np.array([.49,-.15,.02])
        local=(.031,0.,.005,0.)
        p=to_pose(center,R,1.08,local)
        np.testing.assert_allclose(np.r_[p[:2]+PICK_BIAS,p[3]],center+1.08*R@local[:3])
        self.assertAlmostEqual(p[2],30.)

    def test_named_handle_geometries_exist(self):
        m=LoggedMug(.95).m
        for i in range(10):
            self.assertGreaterEqual(m.geom(f"c_mug_handle_{i}").id,0)
        self.assertEqual(set(CANDIDATES),set(PARTS))
        self.assertEqual(set(TARGETED),{"rim","handle"})

    def test_placement_does_not_imply_region_success(self):
        r=summarize([dict(split="train",part="rim",reason="pass",placed=True,
                          part_success=False,target_pair_any=False)])["train"]["rim"]
        self.assertEqual((r["placed"],r["part_success"]),(1,0))


if __name__=="__main__":
    unittest.main()
