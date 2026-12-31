import json
import unittest

import numpy as np

from robot_grasp.so101 import region_guard as guard, region_trials as t
from robot_grasp.vision import novel_depth_proposals as vision


class RegionGuardTests(unittest.TestCase):
    def test_fixed_scan_axis_order_and_failure(self):
        self.assertEqual(guard.fixed_rectangle([35, 33, 37, 34]), ((-33, -34), (35, 37)))
        for failed in (None, [1, 2], [33, np.nan, 34, 35], [33, 0, 34, 35]):
            self.assertIsNone(guard.fixed_rectangle(failed))

    def test_missing_scan_frame_or_scale_abstains(self):
        depth = np.full((vision.PIXELS, vision.PIXELS), vision.CAM[2])
        depth[140:180, 140:180] = .22
        region = guard.fixed_rectangle([34] * 4)
        for vote in (None, True, False):
            self.assertIs(guard.decide(depth, vote, region), vote)
            self.assertIsNone(guard.decide(depth, vote, None))
            self.assertIsNone(guard.decide(None, vote, region))
        for invalid in (1, np.nan, "light"):
            self.assertIsNone(guard.decide(depth, invalid, region))
        depth[150, 150] = np.nan
        self.assertIsNone(guard.decide(depth, True, region))

    def test_raw_frame_api_matches_frozen_votes_at_all_five_masses(self):
        root = t.ROOT / "holdout"
        summary = json.loads((root / "summary.json").read_bytes())
        cases = t.read_xz(root / "cases.json.xz")
        for i in (0, 85, 235, 255):
            for row, case in zip(t.read_xz(root / f"{i:03}.xz"), cases[i:i+5], strict=True):
                depth = t.edge_independent.decode(row["depth"])
                local = case["stress"]["scale"]["light"]
                scans = summary["scans"][str(row["args"][4])]
                actual = [guard.decide(depth, local, s["region_mm"]) for s in scans
                          if tuple(s["offset_mm"]) in t.original.OFFSETS[8]]
                self.assertEqual(actual, case["stress"]["votes"]["calibrated_8"])
