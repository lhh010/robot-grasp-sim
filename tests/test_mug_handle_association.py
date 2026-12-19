import unittest

import mujoco as mj
import numpy as np

from robot_grasp.so101.mug_handle_association import (
    DEV, SPLITS, connected_from, estimate_associated, frame, make_fixture,
)
from robot_grasp.so101.mug_depth_gate import estimate_open_mug
from robot_grasp.so101.mug_rgbd_planning import PIXELS


class HandleAssociation(unittest.TestCase):
    def test_connected_from_no_diagonal_or_depth_jump(self):
        d = np.array([[.201,.203,.211],[.203,.201,.204]])
        mask = np.array([[True, True, True],[False, False, True]])
        np.testing.assert_array_equal(connected_from((0,0),mask,d,max_step=.006),
                                     [[True, True, False],[False, False, False]])
        with self.assertRaises(ValueError):
            connected_from((1,0),mask,d)

    def capture(self, case):
        seed = SPLITS["development"][0][0]
        e = make_fixture(case)
        with mj.Renderer(e.m,PIXELS,PIXELS) as renderer:
            depth = frame(case,seed,e,renderer)
        return depth,e

    def test_detached_control_has_center_but_no_yaw(self):
        depth,e = self.capture(DEV[2])
        self.assertAlmostEqual(estimate_open_mug(depth).yaw_deg,e.yaw,delta=3.)
        p = estimate_associated(depth)
        self.assertLess(np.linalg.norm(p.xy_m-e.start),.002)
        self.assertIsNone(p.yaw_deg)

    def test_genuine_has_yaw_but_seam_dropout_only_center(self):
        depth,e = self.capture(DEV[0])
        p = estimate_associated(depth)
        self.assertAlmostEqual(p.yaw_deg,e.yaw,delta=3.)
        depth,e = self.capture(DEV[-1])
        p = estimate_associated(depth)
        self.assertLess(np.linalg.norm(p.xy_m-e.start),.002)
        self.assertIsNone(p.yaw_deg)

    def test_fresh_holdout_pose_seeds(self):
        self.assertTrue(set(SPLITS["development"][0]).isdisjoint(SPLITS["holdout"][0]))
