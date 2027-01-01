import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.probe_intervals import run
from robot_grasp.so101 import region_guard, region_trials as trials


class ProbeReplayTests(unittest.TestCase):
    def test_fresh_cohorts_and_complete_pairs(self):
        past = set().union(*trials.SEEDS.values(), *run.original.SEEDS.values())
        for split, n in (("dev", 48), ("holdout", 240)):
            self.assertTrue(past.isdisjoint(run.SEEDS[split]))
            past.update(run.SEEDS[split])
            jobs = run.jobs(split)
            self.assertEqual(len(set(jobs)), n)
            for i in range(0, n, 4):
                group = jobs[i:i+4]
                self.assertEqual(len({r[:5] for r in group}), 1)
                self.assertEqual([r[5] for r in group], [135, 140, 145, 155])
            with self.assertRaisesRegex(ValueError, "cohort"):
                run.analyze([], split)

    def test_frozen_inputs_and_gate_are_checked_before_collection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dev").mkdir()
            for name in ("dev/summary.json", "smoke.json", "frozen.json"):
                (root / name).write_bytes((run.ROOT / name).read_bytes())
            with self.assertRaisesRegex(ValueError, "frozen"):
                run.collect(root, "holdout", 1)
            (root / "dev/summary.json").write_text('{"passed": false}')
            with self.assertRaisesRegex(ValueError, "development gate"):
                run.collect(root, "holdout", 1)
            self.assertFalse((root / "holdout").exists())

    def test_gate_detects_unprotected_votes_and_silent_probe_failure(self):
        summary = json.loads((run.ROOT / "dev/summary.json").read_bytes())
        self.assertTrue(run.gate(summary))
        scan = next(iter(summary["scans"].values()))[-1]
        for record, key, new in ((summary["totals"]["stress"]["pooled_8"], "heavy_as_light", 1),
                                 (summary["totals"]["nominal"]["pooled_2"], "leaked", 1),
                                 (summary["paired"]["single"], "lost", 1),
                                 (scan["rejected"], "corner", False),
                                 (scan["rejected"], "outside", False),
                                 (scan, "pooled", None)):
            saved = record[key]
            record[key] = new
            self.assertFalse(run.gate(summary))
            record[key] = saved

    def test_recovered_box_matches_the_public_depth_guard(self):
        root = run.ROOT / "holdout"
        summary = json.loads((root / "summary.json").read_bytes())
        cases = trials.read_xz(root / "cases.json.xz")[204:208]
        for case, row in zip(cases, trials.read_xz(root / "204.xz"), strict=True):
            scans = summary["scans"][str(row["args"][4])]
            region_scans = [s for s in scans if tuple(s["offset_mm"]) in run.original.OFFSETS[8]]
            self.assertEqual(len(region_scans), 4)
            depth = trials.edge_independent.decode(row["depth"])
            vote = case["stress"]["scale"]["light"]
            decisions = [region_guard.decide(depth, vote, s["pooled"]) for s in region_scans]
            self.assertEqual(decisions, case["stress"]["votes"]["pooled_8"])
            if row["args"][-2] < 145:
                self.assertIn(None, case["stress"]["votes"]["single"])
                self.assertEqual(decisions, [True] * 4)
            else:
                self.assertNotIn(True, decisions)
