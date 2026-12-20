import json
import unittest
from collections import Counter

import numpy as np

from robot_grasp.so101 import fixture_coverage as cov

CT = cov.ct


class FixtureCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source, cls.support = [
            json.loads((CT.OUT / f"{name}.json").read_text(encoding="utf-8"))
            for name in ("source", "support")
        ]
        cls.groups = tuple(cov.group_support(cls.support))
        cls.weights = cov.fit_draws(cls.source, cls.support)

    def test_families_have_balanced_identical_data(self):
        expected = Counter((r["seed"], r["item"], tuple(r["action"])) for r in self.support)
        for category in ("cluster", "mixed"):
            rows = [r for family, _, batch in self.groups if family == category for r in batch]
            self.assertEqual(Counter((r["seed"], r["item"], tuple(r["action"])) for r in rows), expected)
        for family, draw, batch in self.groups:
            self.assertEqual(len(batch), 30)
            self.assertEqual(Counter(r["item"] for r in batch), {item: 6 for item in cov.ITEMS})
            self.assertEqual(len({r["seed"] for r in batch}), 3 if family == "mixed" else 1)
            self.assertEqual(draw, int(cov.ASSIGNMENTS[family][draw][0]))

    def test_clustered_first_group_matches_archived_strategy(self):
        old = CT.fit(self.source, self.support)
        for key, other in [("source", "source"), ("adapt_cluster_0", "adapt_5")]:
            np.testing.assert_array_equal(self.weights[key], old[other])

    def test_aliases_pose_terms_when_each_item_has_one_pose(self):
        no_pose_end = 2 * 4 + len(CT.PAIRS) + len(cov.ITEMS) * 4
        for _, _, rows in self.groups:
            x, _ = CT.matrix(rows, True)
            self.assertEqual(np.linalg.matrix_rank(x, tol=1e-10), 25)
            self.assertEqual(np.linalg.matrix_rank(x[:, :no_pose_end], tol=1e-10), 25)

    def test_duplicate_support_action_is_rejected(self):
        altered = list(self.support)
        r = altered[0]
        duplicate = next(i for i, a in enumerate(altered[1:], 1)
                         if (a["seed"], a["item"]) == (r["seed"], r["item"]))
        altered[duplicate] = r
        with self.assertRaisesRegex(ValueError, "duplicate support"):
            list(cov.group_support(altered))

    def test_new_test_fixture_keys_disjoint(self):
        self.assertEqual(len(cov.SEEDS), 12)
        for other in (CT.TEST, CT.FRESH_SEEDS, CT.SUPPORT_SEEDS, CT.SOURCE_SEEDS,
                      cov.baseline.TRAIN, range(5530100, 5530112)):
            self.assertFalse(set(cov.SEEDS) & set(other))
