import unittest

import mujoco as mj
import numpy as np

from robot_grasp.so101.mug_depth_gate import SPLITS, estimate_open_mug, make_scene
from robot_grasp.so101.mug_rgbd_planning import ORIGIN, PIXELS, NoEstimate, capture, estimate_mug


class MugDepthGate(unittest.TestCase):
    def depth(self, label):
        e = make_scene(label)
        e.reset(SPLITS["development"][0][0])
        with mj.Renderer(e.m, PIXELS, PIXELS) as renderer:
            _, depth = capture(e, renderer)
        return depth, e.start, e.yaw

    def test_open_mug_position_and_direction(self):
        depth, xy, yaw = self.depth("mug")
        pick = estimate_open_mug(depth)
        self.assertLess(np.linalg.norm([pick.x_m, pick.y_m] - xy), .002)
        self.assertLess(abs(pick.yaw_deg - yaw), 3.)

    def test_closed_lookalike_rejected_even_when_legacy_estimates(self):
        depth, _, _ = self.depth("closed_with_handle")
        self.assertIsNotNone(estimate_mug(depth))
        with self.assertRaisesRegex(NoEstimate, "cavity"):
            estimate_open_mug(depth)

    def test_open_handleless_control_and_invalid_depth(self):
        depth, _, _ = self.depth("open_no_handle")
        with self.assertRaises(NoEstimate):
            estimate_open_mug(depth)
        with self.assertRaises(NoEstimate):
            estimate_open_mug(np.full((PIXELS, PIXELS), np.nan))
        with self.assertRaises(NoEstimate):
            estimate_open_mug(np.full((PIXELS, PIXELS), ORIGIN[2]))
        with self.assertRaises(ValueError):
            estimate_open_mug(np.zeros((2, 2)))

    def test_scaled_geometry_and_disjoint_fixtures(self):
        nominal, scaled = make_scene("mug"), make_scene("mug", .8)
        for name in ("cube_geom", "mug_wall_0", "mug_handle_0"):
            a, b = nominal.m.geom(name), scaled.m.geom(name)
            np.testing.assert_allclose(b.pos, a.pos * .8)
            meaningful_dims = 3 if name == "mug_wall_0" else 2
            np.testing.assert_allclose(b.size[:meaningful_dims], a.size[:meaningful_dims] * .8)
        self.assertTrue(set(SPLITS["development"][0]).isdisjoint(SPLITS["holdout"][0]))
