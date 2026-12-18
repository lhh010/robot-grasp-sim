"""Regression tests for image-only pose inference and paired simulation."""
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.vision.rgbd import HEIGHT, WIDTH, SHAPES, NoDetection, infer, load_model
from robot_grasp.vision.vision_env import VisionCell, capture
from robot_grasp.vision.vision_lab import measure


class VisualTests(unittest.TestCase):
    def test_blank_frame_fails_closed(self):
        with self.assertRaises(NoDetection):
            infer(np.zeros((HEIGHT, WIDTH, 3)), np.zeros((HEIGHT, WIDTH)), load_model())

    def test_three_shapes_with_glare(self):
        weights = load_model()
        for name in SHAPES:
            env = VisionCell(name)
            with mj.Renderer(env.m, HEIGHT, WIDTH) as renderer:
                for seed in (73013, 72004):
                    env.setup(seed)
                    rgb, d = capture(renderer, env, seed)
                    ref = env.truth()
                    env.setup(72009)
                    pred = infer(rgb, d, weights)
                    err = measure(ref, pred)
                    self.assertEqual(pred.shape, name)
                    self.assertLess(err["xy_mm"], .6)
                    self.assertLess(err["yaw_deg"], 1.)
                    self.assertLess(err["top_mm"], .2)

    def test_command_does_not_query_truth(self):
        env = VisionCell("cube")
        env.setup(73001)
        self.assertIsNone(env.start)
        with self.assertRaises(NoDetection):
            env.trajectory()
        with patch.object(env, "truth", side_effect=AssertionError("pose leak")):
            with mj.Renderer(env.m, HEIGHT, WIDTH) as renderer:
                env.command(infer(*capture(renderer, env, 73001), load_model()))
            list(env.run())
            self.assertTrue(env.score["bilateral_lift"])
            self.assertGreater(len(env.packets), 0)

    def test_camera_changes_only_observation(self):
        env = VisionCell("bar")
        env.setup(73000)
        q = env.d.qpos.copy()
        pos = env.truth()
        params = (env.mass, env.spring, env.mu, env.load, env.pulse_time, env.settings)
        camera = env.d.camera("rgbd").xpos.copy()
        env.setup(73000, shifted=True)
        self.assertEqual(env.truth(), pos)
        np.testing.assert_array_equal(q, env.d.qpos)
        self.assertEqual(params, (env.mass, env.spring, env.mu, env.load, env.pulse_time, env.settings))
        self.assertGreater(np.linalg.norm(camera-env.d.camera("rgbd").xpos), .001)


if __name__ == "__main__":
    unittest.main()
