import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.robots.continuous_control import decode
from robot_grasp.so101.mug_rgbd_planning import (
    DEV, HOLDOUT, ORIGIN, PIXELS, FOCAL, PRINCIPAL, CameraTrial, NoEstimate, PickEstimate,
    backproject, capture, estimate_mug, make_scene,
)


def requested(e):
    waypoints=[]
    def solve(pt,theta,q):
        waypoints.append([*pt,theta])
        return np.array(q)
    with patch.object(e.arm,"solve",side_effect=solve):
        list(e.plan())
    return np.asarray(waypoints)


class CameraPlanning(unittest.TestCase):
    def setUp(self):
        self.e=CameraTrial("so101","mug")
        self.e.reset(DEV[0])
        self.e.action=decode([0.,0.,0.,0.])
        self.e.visual=True
        self.e.estimate=PickEstimate(.389,-.121,12.,100)

    def test_ik_targets_follow_supplied_position_and_heading(self):
        initial=requested(self.e)
        np.testing.assert_allclose(initial[0],[.389,-.121,.159,12.])
        self.e.estimate=PickEstimate(.399,-.114,-3.,110)
        moved=requested(self.e)
        np.testing.assert_allclose(moved[0],[.399,-.114,.159,-3.])
        np.testing.assert_allclose(moved[29,:2], [.399,-.114])
        np.testing.assert_allclose(self.e.observe()["pick_xy_m"], moved[0,:2])
        self.assertEqual(self.e.observe()["yaw_deg"], moved[0,3])
        self.assertTrue(np.all(moved[:,3]==-3.))

    def test_fixture_pose_cannot_change_bound_visual_commands(self):
        before=requested(self.e)
        self.e.start=np.array([.45,-.20])
        self.e.yaw=-33.
        self.e.offset=np.array([.008,.015,18.])
        np.testing.assert_array_equal(requested(self.e),before)
        self.e.estimate=None
        with self.assertRaises(NoEstimate):
            requested(self.e)

    def test_optical_coordinates_and_no_foreground(self):
        np.testing.assert_allclose(backproject(np.array([PRINCIPAL+FOCAL*.01/.2]),
            np.array([PRINCIPAL-FOCAL*.02/.2]),np.array([.2])),
            [[ORIGIN[0]+.01,ORIGIN[1]+.02]])
        with self.assertRaises(NoEstimate):
            estimate_mug(np.full((PIXELS,PIXELS), ORIGIN[2]))
        self.assertTrue(set(DEV).isdisjoint(HOLDOUT))

    def test_cam_captures_synchronized_metric_depth(self):
        e=make_scene()
        e.reset(DEV[0])
        q=e.d.qpos.copy()
        with mj.Renderer(e.m,PIXELS,PIXELS) as renderer:
            rgb,depth=capture(e,renderer)
        self.assertEqual(rgb.shape,(PIXELS,PIXELS,3))
        self.assertAlmostEqual(float(np.median(depth)),ORIGIN[2],places=5)
        self.assertEqual(e.d.time,0.)
        np.testing.assert_array_equal(e.d.qpos,q)
        est=estimate_mug(depth)
        self.assertLess(np.linalg.norm(np.array([est.x_m,est.y_m])-e.start),.005)


if __name__=="__main__":
    unittest.main()
