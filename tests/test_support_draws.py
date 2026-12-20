import gzip
import json
import unittest

import numpy as np

from robot_grasp.robots import continuous_transfer as ct
from robot_grasp.so101 import support_draws as draws


class SupportDrawTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source, cls.support = [json.loads((ct.OUT / f"{name}.json").read_text(encoding="utf-8"))
                                   for name in ("source", "support")]
        cls.weights = draws.fit_draws(cls.source, cls.support)

    def test_original_first_draw_and_ninety_attempt_actors_match(self):
        reference = ct.fit(self.source, self.support)
        for mode in ("source", "adapt_15", "scratch_15"):
            np.testing.assert_array_equal(self.weights[mode], reference[mode])
        np.testing.assert_array_equal(self.weights["adapt_5_4250100"], reference["adapt_5"])
        for row in self.support[:6]:
            ctx = ct.context_row(row)
            np.testing.assert_array_equal(ct.infer(ctx, self.weights, "adapt_5_4250100"),
                                          ct.infer(ctx, reference, "adapt_5"))

    def test_scratch_does_not_depend_on_source_weights(self):
        ctx = ct.context_row(self.support[0])
        perturbed = dict(self.weights, source=100 * self.weights["source"])
        for seed in ct.SUPPORT_SEEDS:
            mode = f"scratch_5_{seed}"
            np.testing.assert_array_equal(ct.infer(ctx, perturbed, mode),
                                          ct.infer(ctx, self.weights, mode))

    def test_duplicate_support_action_rejected(self):
        altered = list(self.support)
        first = altered[0]
        other = next(i for i, r in enumerate(altered[1:], 1)
                     if all(r[k] == first[k] for k in ("robot", "item", "seed")))
        altered[other] = first
        with self.assertRaisesRegex(ValueError, "duplicate support"):
            draws.fit_draws(self.source, altered)

    def test_incomplete_support_draw_rejected(self):
        with self.assertRaisesRegex(ValueError, "six attempts per item"):
            draws.fit_draws(self.source, self.support[:-6])

    def test_fresh_seed_blocks_not_used_in_earlier_splits(self):
        self.assertEqual(len(draws.SEEDS), 12)
        self.assertFalse(set(draws.SEEDS) & set().union(ct.SOURCE_SEEDS, ct.SUPPORT_SEEDS,
                         ct.FRESH_SEEDS, ct.TEST, draws.baseline.TRAIN))

    def test_missing_benchmark_rows_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            draws.validate([], self.weights)

    def test_archived_paired_rollouts_are_complete(self):
        path = ct.ROOT / "experiments" / "so101_support_draws" / "fresh_rollouts.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            rows = json.load(stream)
        draws.validate(rows, self.weights)
        self.assertEqual(len(rows), 720)
        self.assertEqual({r["grip_N"] for r in rows if r["mode"] == "v020_rule"}, {.435})
