import unittest

import numpy as np

from robot_grasp.so101 import load_fusion as f


class FusionTests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(set(f.jobs("dev"))),48)
        self.assertEqual(len(set(f.jobs("holdout"))),240)
        self.assertTrue(set(f.SEEDS["dev"]).isdisjoint(f.SEEDS["holdout"]))
        self.assertTrue(set(f.OBJECTS["dev"]).isdisjoint(f.OBJECTS["holdout"]))

    def test_independent_offsets(self):
        plan = dict(lower=500,close=900)
        jac = np.array([0.,-.3,0.,0.,0.])
        bias = np.full(5,.02)
        pad = np.full(2,.04)
        ref = [(k,"lower",bias,jac,0.,pad) for k in range(1,161,10)]
        lift = [(k,"lift",bias+.135*10.81*jac,jac,1.,pad+.155*10.81/2) for k in (921,931,941)]
        z = f.score(ref+lift,plan,961)
        self.assertAlmostEqual(z["joint"]["upper"],.135)
        self.assertAlmostEqual(z["pads"]["upper"],.155)
        self.assertAlmostEqual(z["fusion"]["upper"],.139)
        self.assertIsNone(f.score(ref+lift,plan,960)["fusion"])
        pad[:] = .16
        z = f.score(ref+lift,plan,961)
        self.assertIsNone(z["fusion"])
        self.assertIsNotNone(z["joint"])

    def test_common_drift_veto(self):
        totals = {s:{"240":{"fusion":dict(light=12,heavy_as_light=0,missing=0)}} for s in f.STREAMS}
        for s in ("missing","contaminated"):
            totals[s]["240"]["fusion"].update(light=0,missing=48)
        z = dict(n=48,totals=totals,physics=dict(strict=48))
        self.assertTrue(f.gate(z))
        totals["shared_drift"]["240"]["fusion"]["heavy_as_light"] = 1
        self.assertFalse(f.gate(z))
