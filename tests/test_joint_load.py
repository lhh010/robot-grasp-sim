import unittest

import numpy as np

from robot_grasp.so101 import joint_load as j


class JointLoadTests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(set(j.jobs("dev"))), 48)
        self.assertEqual(len(set(j.jobs("holdout"))), 240)
        self.assertTrue(set(j.SEEDS["dev"]).isdisjoint(j.SEEDS["holdout"]))
        self.assertTrue(set(j.OBJECTS["dev"]).isdisjoint(j.OBJECTS["holdout"]))

    def test_signed_projection(self):
        jac = np.array([0., -.3, -.1, 0., 0.])
        force = .135*9.81*jac
        self.assertAlmostEqual(j.apparent(force, jac), .135)
        self.assertAlmostEqual(j.apparent(-force, jac), -.135)

    def test_deadline_and_reference(self):
        jac = np.array([0., -.3, -.1, 0., 0.])
        bias = np.full(5,.01)
        packets = [(k, "lower", bias, jac) for k in range(1,161,10)]
        packets += [(k, "lift", bias+.135*9.81*jac, jac) for k in range(711,791,10)]
        self.assertEqual(j.score(packets, 200, 800)["reason"], "missing_load")
        out = j.score(packets, 200, 801)
        self.assertAlmostEqual(out["upper"], .135)
        self.assertEqual(out["latest"], 802)
        self.assertEqual(j.score(packets[1:], 200, 801)["reason"], "missing_reference")
        self.assertEqual(j.score(packets+[(791,"lift",100*jac,jac)],200,801), out)
        for k in range(16):
            packets[k] = (k+1,"lower",np.ones(5),jac)
        self.assertEqual(j.score(packets, 200, 801)["reason"], "contamination")

    def test_channel_not_seeded_by_mass_or_surface(self):
        args = j.jobs("dev")
        def channel(x):
            return j.packets(dict(args=x,plan=dict(lower=200),
                                  trace=[[i,"lower",[],[],0.,[0.]*5,[0.]*5,[1.]*5]
                                         for i in range(1,201,10)]), "stress")
        a, b = channel(args[0]), channel(args[3])
        self.assertGreater(len(a), 0)
        for x,y in zip(a,b,strict=True):
            self.assertEqual(x[:2],y[:2])
            np.testing.assert_array_equal(x[2],y[2])

    def test_no_abstention_shortcut(self):
        totals = {s:{"1000":{"upper":dict(light=0,heavy_as_light=0,missing=48)}} for s in j.STREAMS}
        summary = dict(totals=totals, n=48, physics=dict(strict=48))
        self.assertFalse(j.gate(summary))
        for s in ("nominal","stress","drift"):
            totals[s]["1000"]["upper"].update(light=12,missing=0)
        self.assertTrue(j.gate(summary))
        totals["drift"]["1000"]["upper"]["heavy_as_light"] = 1
        self.assertFalse(j.gate(summary))
