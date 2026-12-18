import unittest
from unittest.mock import patch

import numpy as np

from robot_grasp.robots.continuous_transfer import OUT, TARGET, context, infer
from robot_grasp.so101.fast_slip import FastSlipTrial
from robot_grasp.so101.mug_footprint import FootprintTrial, part_label


class MugFootprintTests(unittest.TestCase):
    def test_translates_actual_pick_not_release(self):
        e = FootprintTrial(TARGET, "mug")
        e.reset(4900100)
        e.action = (0., .02, .46, 0.)
        originals = []
        shifted = []
        for mm, path in [(0, originals), (22, shifted)]:
            e.shift_mm = mm
            def collect(p, yaw, q):
                path.append(np.asarray(p).copy())
                return q
            with patch.object(e.arm, "solve", side_effect=collect):
                list(e.plan())
        delta = .022 * np.array([np.cos(np.deg2rad(e.estimated_yaw)),
                                 np.sin(np.deg2rad(e.estimated_yaw)), 0.])
        for i in (0, 29, 58):  # approach, lower endpoint, lift endpoint
            np.testing.assert_allclose(shifted[i] - originals[i], delta, atol=1e-12)
        np.testing.assert_equal(shifted[-1], originals[-1])

    def test_center_retains_the_original_trace(self):
        e = FootprintTrial(TARGET, "mug")
        base = FastSlipTrial(TARGET, "mug")
        for env in (e, base):
            env.reset(4900100)
        o = e.observe()
        with np.load(OUT / "actors.npz", allow_pickle=False) as actors:
            a = infer(context(TARGET, "mug", o["pick_xy_m"], o["yaw_deg"]),
                      dict(actors), "adapt_15")
        self.assertEqual(e.assay(a, "learned", 0.), base.assay(a, "learned", 0.))
        self.assertEqual([f["label"] for f in e.pre_handover["fingers"]], ["body", "body"])
        self.assertEqual(e.pre_handover["frames"], 30)
        self.assertEqual(e.pre_handover["steps_two_handle"], 0)

    def test_contact_label_is_impulse_not_a_touch(self):
        self.assertEqual(part_label(0., 0.), "none")
        self.assertEqual(part_label(.001, .01), "handle")
        self.assertEqual(part_label(.01, .001), "body")
        self.assertEqual(part_label(.003, .006), "mixed")
