import json
from pathlib import Path
import unittest

from fast_slip import HOLDOUT, run_case
from slip_stress import FINAL


class FastSlipTests(unittest.TestCase):
    def test_identical_baseline_and_prefix(self):
        item, seed = "mug", 4450103
        old = {r["dose_N"]: r for r in json.loads(
            Path("experiments/slip_stress/test.json").read_text(encoding="utf-8"))
            if (r["item"], r["seed"], r["mode"]) == (item, seed, "learned")}
        rows = run_case((item, seed))
        for learned, fast in zip(rows[::2], rows[1::2]):
            self.assertEqual(learned["prefix"], fast["prefix"])
            self.assertEqual(learned["pulse_axis_N"], fast["pulse_axis_N"])
            self.assertEqual(learned["action"], fast["action"])
            self.assertEqual(learned["peak_fast_effort_N"], 0.)
            for k, v in old[learned["dose_N"]].items():
                self.assertEqual(learned[k], v, k)
        self.assertEqual(rows[2]["reason"], "collision")
        self.assertTrue(rows[3]["success"])
        self.assertGreater(rows[3]["peak_fast_effort_N"], 0.)

    def test_seeds_frozen_and_disjoint(self):
        self.assertEqual(len(HOLDOUT), 20)
        self.assertTrue(set(HOLDOUT).isdisjoint(FINAL))
