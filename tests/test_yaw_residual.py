"""Check the bounded heading-only intervention and frozen fit."""
import json
import unittest

import numpy as np

from robot_grasp.so101 import yaw_residual as exp


class YawResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ct = exp.ct
        source, archive, probes = [json.loads(p.read_text(encoding="utf-8"))
                                   for p in (ct.OUT/"source.json", ct.OUT/"support.json", exp.INPUT)]
        cls.weights, diagnostics = exp.az.fit_probes(source, archive, probes)
        cls.fits = exp.estimate(probes, diagnostics)
        cls.ctx = ct.context("so101", "mug", [.39, -.12], 38.)

    def test_frozen_fit_matches_independent_slope_calculation(self):
        np.testing.assert_allclose([f["beta"] for f in self.fits],
                                   [-.15294, -.58835, -.52582], atol=5e-6, rtol=0)
        self.assertTrue(all(abs(f["beta_without_hard_contributions"]) < .003 for f in self.fits))

    def test_exact_zero_beta_is_identity(self):
        a = np.array([.4, -.2, .5, .6])
        w = self.weights
        updated, info = exp.adjust(self.ctx, "mug", a, dict(self.fits[0], beta=0.),
                                   w["source"], w["yaw_nopose_0"])
        np.testing.assert_array_equal(updated, a)
        self.assertEqual(info["delta_deg"], 0.0)

    def test_clips_heading_preserves_other_axes_and_caps_yaw(self):
        a = np.array([.02, -.2, .5, .6])
        w = self.weights
        updated, info = exp.adjust(self.ctx, "mug", a, dict(self.fits[0], beta=1000.),
                                   w["source"], w["yaw_nopose_0"])
        np.testing.assert_array_equal(updated[1:], a[1:])
        self.assertAlmostEqual(updated[0]-a[0], exp.MAX_DELTA)
        self.assertTrue(info["heading_clamped"] and info["cap_hit"])

    def test_hard_action_bounds_cannot_be_exceeded(self):
        a = np.array([1., -.2, .5, .6])
        w = self.weights
        updated, info = exp.adjust(self.ctx, "mug", a, dict(self.fits[0], beta=1000.),
                                   w["source"], w["yaw_nopose_0"])
        np.testing.assert_array_equal(updated, a)
        self.assertTrue(info["action_bound_hit"])
        self.assertEqual(json.loads(json.dumps(info)), info)

    def test_disjoint_new_holdout(self):
        ct = exp.ct
        old = set().union(ct.SUPPORT_SEEDS, ct.SOURCE_SEEDS, ct.TEST, ct.FRESH_SEEDS, exp.baseline.TRAIN,
                          exp.az.SEEDS, *(range(s, s+12) for s in (5530100, 5540100, 5550100)))
        self.assertTrue(old.isdisjoint(exp.SEEDS))
