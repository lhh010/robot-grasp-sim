import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from robot_grasp.so101 import region_trials as t


class RegionTrialTests(unittest.TestCase):
    def test_five_masses_and_fresh_seeds(self):
        past = set().union(*t.original.SEEDS.values())
        self.assertTrue(set(t.SEEDS["dev"]).isdisjoint(t.SEEDS["holdout"]))
        for split, n in (("dev", 60), ("holdout", 300)):
            cohort = t.jobs(split)
            self.assertEqual(len(set(cohort)), n)
            self.assertTrue(set(t.SEEDS[split]).isdisjoint(past))
            for i in range(0, n, 5):
                block = cohort[i:i+5]
                self.assertEqual(len({a[:5] for a in block}), 1)
                self.assertEqual([a[-2] for a in block], [135, 140, 145, 150, 155])
        with self.assertRaisesRegex(ValueError, "cohort"):
            t.analyze([], "holdout", {})

    def test_near_threshold_counts_are_per_object(self):
        def case(mass, votes, excluded=0.):
            return dict(args=["dev", "box", 37, 43, 1, mass, 1.], excluded_g=excluded,
                        stress=dict(votes=dict(test=votes)))

        rows = [case(135, [True, None, True, True], 5.),
                case(140, [True] * 4), case(145, [None, False, True, None], 5.01),
                case(150, [False] * 4), case(155, [True] * 4)]
        self.assertEqual(t.counts(rows, "stress", "test"),
                         dict(light=1, heavy_as_light=2, missing=2, leaked=1,
                              by_mass={"135": 0, "140": 1, "145": 1, "150": 0, "155": 1}))

    def test_both_original_false_lights_abstain_in_every_direction(self):
        root = t.ROOT / "regression/holdout"
        scans = json.loads((root / "summary.json").read_bytes())["scans"]
        for name in ("004", "072"):
            row = t.read_xz(t.original.ROOT / f"holdout/{name}.xz")[1]
            self.assertEqual(row["args"][-2], 155)
            record = t.evaluate(row, scans[str(row["args"][4])])
            self.assertGreater(record["excluded_g"], 35.)
            for stream in t.original.STREAMS:
                votes = record[stream]["votes"]
                self.assertIn(True, votes["guard_8"])
                self.assertEqual(votes["calibrated_8"], [None] * 4)

    def test_failed_or_mutated_development_blocks_collection(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "dev").mkdir()
            for passed, error in ((False, "development gate"), (True, "frozen calibration")):
                t.original.write_json(root / "dev/summary.json", dict(passed=passed))
                if passed:
                    for name in ("smoke.json", "probe.xz"):
                        (root / name).touch()
                    t.original.write_json(root / "frozen.json", t.manifest(root))
                    (root / "probe.xz").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, error):
                    t.collect(root, "holdout", 1)
                self.assertFalse((root / "holdout").exists())

    def test_gate_rejects_leakage_weak_coverage_and_failed_calibration(self):
        summary = json.loads((t.ROOT / "dev/summary.json").read_bytes())
        self.assertTrue(t.gate(summary))
        z = summary["totals"]["stress"]["calibrated_8"]
        scan = next(iter(summary["scans"].values()))[0]
        for obj, key, bad in ((z, "heavy_as_light", 1), (z, "leaked", 1),
                              (z["by_mass"], "135", 5), (scan, "recovered", False),
                              (scan, "corner_rejected", False), (scan, "flip_reads", 88)):
            saved, obj[key] = obj[key], bad
            self.assertFalse(t.gate(summary))
            obj[key] = saved
