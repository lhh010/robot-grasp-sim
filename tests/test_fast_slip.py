import json
from pathlib import Path
import unittest

from robot_grasp.so101.fast_slip import HOLDOUT, run_case
from robot_grasp.so101.slip_stress import FINAL, run_item


class FastSlipTests(unittest.TestCase):
    def test_archived_baselines(self):
        expected = {(item, seed, dose) for item in ("mug", "bottle")
                    for seed in FINAL for dose in (0., .65, 1.)}

        def archived(path):
            records = json.loads(Path(path).read_text(encoding="utf-8"))
            rows = [r for r in records if r["item"] in ("mug", "bottle")
                    and r["mode"] == "learned"]
            index = {(r["item"], r["seed"], r["dose_N"]): r for r in rows}
            self.assertEqual(len(rows), len(index))
            self.assertEqual(set(index), expected)
            return index

        old = archived("experiments/slip_stress/test.json")
        new = archived("experiments/fast_slip/development.json")
        for case, reference in old.items():
            with self.subTest(case=case):
                self.assertEqual({k: new[case][k] for k in reference}, reference)

    def test_identical_baseline_and_prefix(self):
        # Compare the two controllers in one runtime, including raw state hashes.
        item, seed = "mug", 4450103
        doses = (0., .65, 1.)
        live = run_item((item, [seed], doses, ["learned"]))
        rows = run_case((item, seed))
        self.assertEqual([r["dose_N"] for r in live], list(doses))
        self.assertEqual([(r["dose_N"], r["mode"]) for r in rows],
                         [(d, m) for d in doses for m in ("learned", "fast")])
        for reference, learned, fast in zip(live, rows[::2], rows[1::2]):
            self.assertTrue(learned["prefix"])
            self.assertEqual(learned["prefix"], fast["prefix"])
            self.assertEqual(learned["pulse_axis_N"], fast["pulse_axis_N"])
            self.assertEqual(learned["action"], fast["action"])
            self.assertEqual(learned["peak_fast_effort_N"], 0.)
            for k, v in reference.items():
                self.assertEqual(learned[k], v, k)
        self.assertEqual(rows[2]["reason"], "collision")
        self.assertTrue(rows[3]["success"])
        self.assertGreater(rows[3]["peak_fast_effort_N"], 0.)

    def test_seeds_frozen_and_disjoint(self):
        self.assertEqual(len(HOLDOUT), 20)
        self.assertTrue(set(HOLDOUT).isdisjoint(FINAL))
