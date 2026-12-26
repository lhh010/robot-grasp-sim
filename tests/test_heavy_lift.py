import copy
from pathlib import Path
import unittest

from robot_grasp.robots import heavy_lift as h


class HeavyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = h.p.cal.load(Path("experiments/heavy_lift/dev"))

    def test_split(self):
        for table in (h.SEEDS,h.DIMS):
            self.assertTrue(set(table["dev"]).isdisjoint(table["holdout"]))
        h.validate(self.rows,"dev")
        with self.assertRaises(ValueError):
            h.validate(self.rows[:-1],"dev")

    def test_no_duplicate_timing_or_different_reset(self):
        for change in ("path","initial"):
            rows = copy.deepcopy(self.rows)
            pair = rows[0]["profiles"]
            if change=="path":
                pair["quintic"]["path_hash"] = pair["baseline"]["path_hash"]
            else:
                for r in pair["quintic"]["values"][h.KEY]:
                    r["initial"] = "other"
            with self.subTest(change=change),self.assertRaises(ValueError):
                h.validate(rows,"dev")

    def test_paired_counts(self):
        report = h.describe(self.rows)
        self.assertEqual(report["oracle"],16)
        self.assertEqual(report["paired"]["baseline_0.6_to_baseline_0.75"]["strict"],
                         dict(new=16,removed=0))
        self.assertEqual(report["paired"]["baseline_0.6_to_quintic_0.6"]["strict"]["new"],0)

    def test_rejected_profile_counted_twice(self):
        row = copy.deepcopy(self.rows[0])
        row["profiles"]["quintic"] = dict(status="ik_reject",values={})
        s = h.describe([row])
        self.assertEqual(s["n"],1)
        self.assertEqual(s["modes"]["quintic_0.6"]["reject"],1)
        self.assertEqual(s["modes"]["quintic_0.75"]["reject"],1)

    def test_replay_original_path(self):
        row = self.rows[0]
        obs = row["input"]
        item = h.p.pick.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
        ref = h.p.run_arm(h.p.PhysicalTrial("so101",item),obs,physics=h.PHYSICS,grips=(.6,))
        replay = h.p.run_arm(h.HeavyTrial("so101",item),obs,physics=h.PHYSICS,grips=(.6,))
        self.assertEqual(ref,replay)
        self.assertEqual(ref["status"],"admitted")
