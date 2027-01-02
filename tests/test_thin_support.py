"""Checks for same-height support ambiguity and the alpha.99 control."""
from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.isolated_selection import bench, thin
from robot_grasp.so101 import order_ablation, target_order


class ThinSupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [bench.read_xz(path) for path in sorted(thin.ROOT.glob("*.xz"))]

    def test_matched_geometry_and_denominators(self):
        self.assertEqual(len(self.rows), 64)
        for start in range(0, len(self.rows), 4):
            direct, gray2, gray6, green2 = self.rows[start:start+4]
            items = direct["truth"]["items"]
            i = direct["job"][0] % 2
            self.assertTrue(items[i]["eligible"])
            for pad in (gray2, gray6, green2):
                expected = deepcopy(items)
                expected[i]["eligible"] = False
                self.assertEqual(pad["truth"]["items"], expected)
                self.assertEqual(pad["job"][::2], direct["job"][::2])
        with self.assertRaisesRegex(ValueError, "missing"):
            thin.analyze(self.rows[:-1])
        changed = deepcopy(self.rows)
        changed[0]["truth"]["items"][0]["eligible"] = False
        with self.assertRaisesRegex(ValueError, "labels"):
            thin.analyze(changed)

    def test_top_matches_alpha99_and_only_requests_low_on_a_fit(self):
        for row in self.rows[:8]:
            reader = Mock(side_effect=row["frames"].__getitem__)
            fits, counts, choices = thin.decide(reader)
            obs = target_order.observe(row["frames"]["top"], "top")
            original = [target_order.fit(obs, b) for b in target_order.BAYS]
            self.assertEqual(fits, original)
            i = order_ablation.choose(original, "filter")
            self.assertEqual(choices["top"], dict(index=i, frames=1))
            self.assertEqual(choices["reject"], dict(index=None, frames=1))
            self.assertEqual(reader.call_count, 1+int(i is not None))
            for name in ("wide", "narrow"):
                self.assertEqual(choices[name]["frames"], reader.call_count)
                self.assertEqual(choices[name]["index"], i if counts.get(name, 0) >= 6 else None)

    def test_incomplete_pregrasp_evidence_stops_before_low_view(self):
        original = target_order.vision.free_witness
        for index in (16, 32):
            seen = []

            def inspect(points, observations):
                ok, count = original(points, observations)
                seen.append((int(count), len(points)))
                return ok, count

            with patch.object(target_order.vision, "free_witness", inspect):
                frames = {"top": self.rows[index]["frames"]["top"]}
                _, _, decisions = thin.decide(frames.__getitem__)
            self.assertEqual(sorted(seen), [(36, 72), (66, 72)])
            self.assertIsNone(decisions["top"]["index"])

    def test_green_pad_remains_a_counterexample(self):
        direct, pad = self.rows[0], self.rows[3]
        self.assertEqual(direct["frames"]["top"], pad["frames"]["top"])
        for row, outcome in ((direct, "correct"), (pad, "support_or_identity")):
            fits, counts, decisions = thin.decide(row["frames"].__getitem__)
            self.assertGreaterEqual(counts["narrow"], 6)
            choice = dict(index=decisions["narrow"]["index"], attempts=[fits])
            self.assertEqual(target_order.score(choice, row["truth"]), outcome)

    def test_missing_marker_never_opens_a_second_view(self):
        frames = deepcopy(self.rows[0]["frames"])
        # Remove all colour without touching depth or exposing the low image.
        frames["top"][0] = thin.encode(np.zeros((target_order.N, target_order.N, 3), "u1"))
        _, counts, choices = thin.decide({"top": frames["top"]}.__getitem__)
        self.assertFalse(counts)
        self.assertTrue(all(d == dict(index=None, frames=1) for d in choices.values()))
