import unittest

import numpy as np

from robot_grasp.so101 import early_joint_load as e


class EarlyJointTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(len(set(e.jobs("dev"))),48)
        self.assertEqual(len(set(e.jobs("holdout"))),240)
        self.assertTrue(set(e.SEEDS["dev"]).isdisjoint(e.SEEDS["holdout"]))
        self.assertTrue(set(e.OBJECTS["dev"]).isdisjoint(e.OBJECTS["holdout"]))

    def test_usable_and_inertia(self):
        plan = dict(lower=500,close=900)
        jac = np.array([0.,-.4,0.,0.,0.])
        bias = np.full(5,.02)
        ref = [(i,"lower",bias,jac,0.) for i in range(1,161,10)]
        lift = [(i,"lift",bias+.135*10.81*jac,jac,1.) for i in (911,921,931,941,1001)]
        self.assertEqual(e.score(ref+lift,plan,960)["reason"],"missing_load")
        z = e.score(ref+lift,plan,961)
        self.assertEqual(z["latest"],962)
        self.assertEqual(z["n"],3)
        self.assertGreater(z["static"],.145)
        self.assertAlmostEqual(z["upper"],.135)
        self.assertEqual(e.score(ref+lift,plan,1100),z)

    def test_saturation_filter_and_backward_difference(self):
        tr = [[i*10+1,"lift",[],[],i*i*.0002,[0.]*5,[0.]*5,[1.]*5] for i in range(6)]
        tr[3][6][1] = -2.94
        tr[4][5][3] = 2.94
        row = dict(args=e.jobs("dev")[0],plan={"lower":0},trace=tr)
        data = e.delivered(row,"ideal")
        self.assertEqual([x[0] for x in data],[21,51])
        self.assertAlmostEqual(data[0][-1],1.)

    def test_gate_uses_primary(self):
        totals = {s:{"240":{"upper":dict(light=12,heavy_as_light=0,missing=0)}} for s in e.STREAMS}
        for s in ("missing","contaminated"):
            totals[s]["240"]["upper"].update(light=0,missing=48)
        z = dict(n=48,totals=totals,physics=dict(strict=48))
        self.assertTrue(e.gate(z))
        totals["stress"]["240"]["upper"]["light"] = 11
        self.assertFalse(e.gate(z))
