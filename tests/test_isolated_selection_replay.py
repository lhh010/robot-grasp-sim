"""Contract checks at the boundary between observations and offline truth."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.isolated_selection import bench, preflight, run


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {row["job"][-1]: row for row in bench.read_xz(run.ROOT/"smoke/000.xz")}

    def test_balanced_disjoint_groups(self):
        seen = set()
        for split, size in (("smoke", 8), ("dev", 64), ("holdout", 480)):
            self.assertTrue(seen.isdisjoint(bench.SEEDS[split]))
            seen.update(bench.SEEDS[split])
            jobs = bench.jobs(split)
            self.assertEqual(len(set(jobs)), size)
            if split != "smoke":
                for scene in ("stack", "seam"):
                    priority = [item["kind"] for job in jobs if job[-1] == scene
                                for item in bench.objects(job) if item["tag"] == "red"]
                    self.assertEqual(priority.count(scene)*2, len(priority))
            with self.assertRaisesRegex(ValueError, "missing"):
                run.summarize([], split)

    def test_counterexamples_are_retained(self):
        prior = preflight.verify()
        self.assertEqual(prior["alpha.96"]["isolated_common_low"]["heavy_as_light"], 9)
        with self.assertRaises(ValueError):
            preflight.recount([{"job": [0]*5+[135]}]*2, lambda c: False, {}, 1)

    def test_support_classification_uses_forces(self):
        for key, row in self.rows.items():
            audit = run.physics(row)
            self.assertTrue(audit["stable"])
            self.assertEqual(any(audit["eligible"]), key not in ("unsafe", "unmarked"))
        tampered = deepcopy(self.rows["clear"])
        for forces, _ in tampered["trace"]:
            forces[0][1] -= 12
            forces[0][2] += 12
        audit = run.physics(tampered)
        self.assertFalse(audit["eligible"][0])
        self.assertFalse(audit["stable"])
        self.assertEqual(audit["observed"][0], "stack")
        tampered["trace"].pop()
        with self.assertRaisesRegex(ValueError, "trace"):
            run.physics(tampered)

    def test_pose_identity_width_and_seam_are_independent_checks(self):
        row = self.rows["clear"]
        obj = row["items"][0]
        audit = run.physics(row)
        ok = dict(xy_mm=obj["actual_mm"][:2], tag=obj["tag"], opening_mm=50.)
        self.assertEqual(run.score(ok, row, audit), "correct")
        for attr, value, reason in (("tag", "other", "identity"), ("opening_mm", 65., "opening"),
                                    ("opening_mm", 12., "opening"), ("xy_mm", [0, 0], "position")):
            self.assertEqual(run.score(dict(ok, **{attr: value}), row, audit), reason)
        row = self.rows["seam"]
        obj = next(o for o in row["items"] if o["kind"] == "seam")
        move = dict(ok, xy_mm=obj["actual_mm"][:2], tag=obj["tag"])
        self.assertEqual(run.score(move, row, run.physics(row)), "seam")

    def test_fixed_and_active_log_only_requested_views(self):
        for layout, side in (("left", "right"), ("right", "left")):
            row = self.rows[layout]
            frames = {v: bench.decode(row["frames"][v]) for v in ("front", side)}
            result, _ = run.predict(frames, "active")
            self.assertEqual([t["view"] for t in result["trace"]], ["front", side])
        with self.assertRaisesRegex(ValueError, "corrupt"):
            bench.decode("eJwDAAAAAAE=")  # compressed empty payload

    def test_holdout_requires_development_before_any_capture(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"dev").mkdir()
            (root/"dev/summary.json").write_text(json.dumps({"passed": False}))
            with self.assertRaisesRegex(ValueError, "development"):
                run.check_dev(root)
            self.assertFalse((root/"holdout").exists())
