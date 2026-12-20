"""Validation of the frozen sampling and estimator contrasts."""
import json
import unittest

import numpy as np

from robot_grasp.so101 import azimuth_support as exp


class AzimuthSupportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ct = exp.ct
        cls.source, cls.archived = [json.loads((ct.OUT / f"{name}.json").read_text(encoding="utf-8"))
                                   for name in ("source", "support")]
        fixture = {(r["seed"], r["item"]): r for r in cls.archived}
        # Structural unit test only; no fabricated rows enter the experiment.
        cls.design = [dict(row, action=list(a)) for row in fixture.values() for a in exp.PROBE_ACTIONS]

    def test_identical_yaw_contrast_non_azimuth_commands_fixed(self):
        from robot_grasp.robots.continuous_control import decode
        commands = [decode(a) for a in exp.PROBE_ACTIONS]
        self.assertEqual([x[0] for x in commands], [-12, 0, 12])
        self.assertEqual(len({x[1:] for x in commands}), 1)

    def test_three_draws_two_poses_per_object_at_equal_budget(self):
        for draw, scenes in enumerate(exp.probe_draws(self.design)):
            self.assertEqual(sum(map(len, scenes)), 30)
            for i, item in enumerate(exp.ITEMS):
                pair = scenes[2*i:2*i+2]
                self.assertEqual({s[0]["item"] for s in pair}, {item})
                self.assertEqual(set(exp.ct.SUPPORT_SEEDS)-{s[0]["seed"] for s in pair},
                                 {4250100 + (draw+i) % 3})

    def test_probes_reject_duplicates_and_incomplete_data(self):
        for rows in (self.design[:-1], self.design + [self.design[0]]):
            with self.assertRaises(ValueError):
                list(exp.probe_draws(rows))

    def test_original_source_is_frozen_and_ablated_features_are_zero(self):
        w, details = exp.fit_probes(self.source, self.archived, self.design)
        np.testing.assert_array_equal(w["source"], exp.ct.fit(self.source, self.archived)["source"])
        for i in range(3):
            self.assertTrue(np.all(w[f"yaw_nopose_{i}"][34:] == 0))
        self.assertEqual(len(details), 15)
        recovery = [r["recovery_fraction"] for r in details]
        self.assertTrue(all(0.01 < x < 0.04 for x in recovery))

    def test_fresh_seeds_disjoint_from_training_and_recent_holdouts(self):
        other = set().union(exp.ct.SOURCE_SEEDS, exp.ct.SUPPORT_SEEDS, exp.ct.TEST,
                           exp.ct.FRESH_SEEDS, exp.baseline.TRAIN,
                           range(5530100, 5530112), range(5540100, 5540112), range(5550100, 5550112))
        self.assertTrue(set(exp.SEEDS).isdisjoint(other))
