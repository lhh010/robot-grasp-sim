"""Synthetic camera and point-cloud tests for the static target selector."""
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from robot_grasp.so101 import isolated_selection as policy


def scene(red_y=40., blue_y=None, half_x=18., feet=8, blocker_x=None):
    """Two possible green bodies, with optional top labels and foreground."""
    empty = np.empty((0, 3))
    obs = dict(red=empty, blue=empty, high=empty)
    bodies = []
    for tag, x, y in (("red", -45., red_y), ("blue", 45., blue_y)):
        if y is None:
            continue
        obs[tag] = np.array([[x+i, y+j, 41.] for i in range(-2, 3) for j in (-1, 0, 1)])
        bodies.extend([x+i, y+j, 40.] for i in np.linspace(-half_x, half_x, 9)
                      for j in np.linspace(-15., 15., 7))
        bodies.extend([x+i, y-15., 5.] for i in range(feet))
    obs["green"] = np.asarray(bodies).reshape(-1, 3)
    if blocker_x is not None:
        obs["high"] = np.array([[blocker_x, -70., 105.+i] for i in range(10)])
    return obs


class SelectionTests(unittest.TestCase):
    def run_views(self, mode, *frames):
        # The mock exposes exactly the budgeted frames. An extra read fails.
        reader = Mock(side_effect=frames)
        with patch.object(policy, "cloud", side_effect=lambda frame, view: frame):
            result = policy.select(reader, mode)
        self.assertEqual(reader.call_args_list, [call(t["view"]) for t in result["trace"]])
        self.assertLessEqual(reader.call_count, 2)
        return result

    def test_order_checked_and_rank_use_same_visible_candidates(self):
        obs = scene(red_y=8., blue_y=-45.)
        order = self.run_views("order", obs)
        checked = self.run_views("checked", obs)
        rank = self.run_views("rank", obs)
        self.assertEqual(order["trace"], checked["trace"])
        self.assertEqual(checked["trace"], rank["trace"])
        self.assertEqual(order["choice"]["reason"], "seam")
        self.assertIsNone(checked["choice"])
        self.assertEqual(checked["reason"], "isolation")
        self.assertEqual(rank["choice"]["tag"], "blue")

    def test_rank_prefers_larger_clearance_without_second_read(self):
        obs = scene(red_y=30., blue_y=-45.)
        self.assertEqual(self.run_views("checked", obs)["choice"]["tag"], "red")
        for mode in ("rank", "fixed", "active"):
            self.assertEqual(self.run_views(mode, obs)["choice"]["tag"], "blue")

    def test_reobserve_opposite_blocker_and_stop_at_budget(self):
        for blocker_x, side in ((50., "left"), (-50., "right")):
            blocked = scene(red_y=None, blocker_x=blocker_x)
            for mode, second in (("fixed", "right"), ("active", side)):
                hit = self.run_views(mode, blocked, scene())
                self.assertEqual([t["view"] for t in hit["trace"]], ["front", second])
                self.assertEqual(hit["choice"]["tag"], "red")
                miss = self.run_views(mode, blocked, blocked)
                self.assertIsNone(miss["choice"])
                self.assertEqual(miss["reason"], "identity_or_extent")
                self.assertEqual(len(miss["trace"]), 2)

    def test_unmarked_and_conflicting_markers(self):
        obs = scene()
        obs["red"] = np.empty((0, 3))
        self.assertIsNone(self.run_views("order", obs)["choice"])
        obs = scene(blue_y=40.)
        obs["red"] = np.vstack([obs["red"], obs["blue"]])
        obs["blue"] = np.empty((0, 3))
        self.assertIsNone(self.run_views("active", obs, obs)["choice"])

    def test_seam_and_low_wall_evidence(self):
        for y, feet, reason in ((21.9, 6, "seam"), (-22., 5, "no_base"), (22., 6, "isolated")):
            obs = scene(red_y=y, feet=feet)
            self.assertEqual(policy.candidate(obs, "red")["reason"], reason)
            self.assertEqual(self.run_views("rank", obs)["choice"] is not None, reason == "isolated")
        self.assertIsNone(self.run_views("active", scene(feet=0), scene(feet=0))["choice"])

    def test_opening_limit_and_partial_top(self):
        at_limit = policy.candidate(scene(half_x=27.5), "red")
        self.assertEqual(at_limit["opening_mm"], 64.)
        self.assertIsNone(policy.candidate(scene(half_x=27.6), "red"))
        obs = scene()
        obs["green"] = obs["green"][obs["green"][:, 0] <= -36.]
        self.assertIsNone(policy.candidate(obs, "red"))

    def test_invalid_frames_do_not_trigger_unbudgeted_retries(self):
        n = policy.PIXELS
        rgb = np.zeros((n, n, 3), np.uint8)
        depth = np.full((n, n), 4000, np.uint16)
        for frame in (None, (), (rgb[:-1], depth), (rgb, depth[:-1]), (rgb, depth * 0),
                      (rgb.astype(float), depth), (rgb, np.full_like(depth, np.nan, dtype=float))):
            reader = Mock(return_value=frame)
            self.assertEqual(policy.select(reader)["reason"], "invalid_frame")
            reader.assert_called_once_with("front")
        reader = Mock(side_effect=[(rgb, depth), None])
        result = policy.select(reader)
        self.assertEqual(result["reason"], "invalid_frame")
        self.assertIsNone(result["choice"])
        self.assertEqual(reader.call_count, 2)

    def test_calibrated_axes_reconstruct_optical_axis(self):
        n = policy.PIXELS
        rgb = np.zeros((n, n, 3), np.uint8)
        depth = np.zeros((n, n), np.uint16)
        middle = slice(n//2 - 1, n//2 + 1)
        rgb[middle, middle, 0] = 200
        for view in policy.VIEWS:
            origin, _ = policy.camera(view)
            depth[middle, middle] = round(10 * np.linalg.norm(origin - [0., 25., 25.]))
            obs = policy.cloud((rgb, depth), view)
            self.assertEqual(obs["red"].shape, (4, 3))
            self.assertEqual(len(obs["blue"]), 0)
            np.testing.assert_allclose(obs["red"].mean(axis=0), [0., 25., 25.], atol=.05)
