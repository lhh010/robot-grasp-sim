import unittest

import numpy as np

from robot_grasp.so101 import edge_independent, region_probe as probe
from robot_grasp.vision import novel_depth_proposals as vision


def sphere_depth(x_mm, y_mm):
    """Analytic ray-sphere intersections, without a renderer or GL context."""
    axis = (np.arange(vision.PIXELS) - (vision.PIXELS - 1) / 2) / vision.FOCAL
    u, v = np.meshgrid(axis, -axis)
    x, y, z = x_mm / 1000, y_mm / 1000, vision.CAM[2] - .010
    a = u**2 + v**2 + 1
    b = u*x + v*y + z
    disc = b**2 - a * (x**2 + y**2 + z**2 - .010**2)
    return np.where(disc >= 0, (b - np.sqrt(disc.clip(min=0))) / a, vision.CAM[2])


class RegionProbeTests(unittest.TestCase):
    def test_position_from_frame_only_and_load_from_all_steps(self):
        x, y = vision.CAM[:2]
        inside = [[x + .036, y - .036, 100.]]
        outside = [[x + .0361, y - .036, 100.]]
        row = dict(point=[9., 10.], frame=edge_independent.encode(sphere_depth(36., -36.)),
                   contacts=[inside] * 41 + [outside] * 9)
        np.testing.assert_allclose(probe.observe(row), (36., -36., 82.), atol=1e-4)
        row["contacts"] = [outside] * 50
        self.assertEqual(probe.observe(row)[2], 0.)

    def test_missing_clipped_or_inconsistent_sphere(self):
        blank = np.full((vision.PIXELS,) * 2, vision.CAM[2])
        plane = blank.copy()
        plane[120:140, 150:170] = .24
        invalid = sphere_depth(-4., 7.)
        invalid[0, 0] = np.nan
        for depth in (blank, plane, invalid, sphere_depth(77., 0.)):
            with self.assertRaises(ValueError):
                probe.center_mm(depth)

    def test_malformed_measurements(self):
        frame = edge_independent.encode(sphere_depth(0., 0.))
        for step in ([], None, [[0., 0., np.nan]], [[0., 0., -1.]], [[0., 0.]]):
            with self.assertRaises(ValueError):
                probe.observe(dict(frame=frame, contacts=[step] * 50))
        with self.assertRaises(ValueError):
            probe.observe(dict(frame=frame, contacts=[[[.39, -.12, 100.]]] * 49))
        with self.assertRaises(ValueError):
            probe.observe(dict(contacts=[[[.39, -.12, 100.]]] * 50))
