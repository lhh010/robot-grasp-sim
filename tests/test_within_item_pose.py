"""Structural checks on the frozen, reward-blind support experiment."""
import json
import unittest
from collections import Counter
import numpy as np
from robot_grasp.so101 import within_item_pose as pose

CT = pose.ct
EXPECTED = (
    ((1,4,2,3),(0,2,2,5),(0,2,1,4),(1,5,2,5),(0,3,2,2)),
    ((0,2,2,3),(0,2,1,2),(1,2,2,2),(0,2,2,5),(0,2,1,3)),
    ((0,3,1,2),(1,2,2,5),(0,2,2,5),(0,2,1,2),(1,3,2,5)),
)


class WithinItemPoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source, cls.support = [json.loads((CT.OUT / f"{n}.json").read_text(encoding="utf-8"))
                                   for n in ("source", "support")]
        cls.index = pose.support_index(cls.support)
        cls.w = pose.fit_draws(cls.source, cls.support)

    def test_fixed_design_matches_reward_blind_preregistration(self):
        for i in range(3):
            groups = list(pose.triplets(self.index, i))
            self.assertEqual(len(groups), 10)
            for k, (sa, ai, sb, bi) in enumerate(EXPECTED[i]):
                item = pose.ITEMS[k]
                for group, seed, action in zip(groups[2*k:2*k+2], (4250100+sa, 4250100+sb), (ai, bi)):
                    self.assertEqual(group, [self.index[(seed, item, j)] for j in (0, 1, action)])
        counts = Counter((g[0]["item"], g[0]["seed"]) for i in range(3)
                         for g in pose.triplets(self.index, i))
        self.assertEqual(len(counts), 15)
        self.assertEqual(set(counts.values()), {2})

    def test_pose_interactions_add_two_rank_directions(self):
        for i in range(3):
            x, y = pose.matrix_triplets(tuple(pose.triplets(self.index, i)), local=True)
            self.assertEqual(x.shape, (30, 46))
            self.assertEqual(np.linalg.matrix_rank(x, tol=1e-10), 17)
            self.assertEqual(np.linalg.matrix_rank(x[:, :34], tol=1e-10), 15)
            self.assertTrue(np.allclose(y.reshape(-1, 3).sum(axis=1), 0))

    def test_same_frozen_source_and_zero_padded_ablation(self):
        original = CT.fit(self.source, self.support)["source"]
        np.testing.assert_array_equal(self.w["source"], original)
        for i in range(3):
            for fit in ("transfer", "scratch"):
                self.assertEqual(len(self.w[f"{fit}_pose_{i}"]), 46)
                np.testing.assert_array_equal(self.w[f"{fit}_nopose_{i}"][34:], np.zeros(12))

    def test_support_validation_rejects_duplicate_action(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pose.support_index([*self.support, self.support[0]])

    def test_validation_rejects_invalid_centering_group(self):
        group = next(pose.triplets(self.index, 0))
        with self.assertRaisesRegex(ValueError, "three actions"):
            pose.matrix_triplets([group[:2]], local=True)

    def test_new_evaluation_fixtures_are_disjoint(self):
        for other in (CT.TEST, CT.FRESH_SEEDS, CT.SUPPORT_SEEDS, CT.SOURCE_SEEDS, pose.baseline.TRAIN,
                      range(5530100, 5530112), range(5540100, 5540112)):
            self.assertFalse(set(pose.SEEDS) & set(other))
