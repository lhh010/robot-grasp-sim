import json
import unittest

import numpy as np

from robot_grasp.robots.continuous_control import ContinuousTrial
from robot_grasp.robots.continuous_transfer import OUT, context, infer
from robot_grasp.so101.slip_stress import FINAL, PILOT, RESULTS, PULSE_TICKS, StressTrial, assert_pairs


class SlipStressTests(unittest.TestCase):
    def test_prefix_and_zero_control(self):
        item,seed="bottle",4450100
        b=ContinuousTrial("so101",item)
        e=StressTrial("so101",item)
        b.reset(seed,True)
        o=b.observe()
        with np.load(OUT/"actors.npz",allow_pickle=False) as f:
            a=infer(context("so101",item,o["pick_xy_m"],o["yaw_deg"]),dict(f),"adapt_15")
        guard=a.copy()
        guard[3]=-1
        expected=b.evaluate(guard)
        e.reset(seed)
        zero=e.assay(a,"guard",0.)
        self.assertTrue(zero["eligible"])
        for f in ("success","reason","peak_N","error_mm","seconds"):
            self.assertEqual(zero[f],expected[f])
        for mode in ("guard","learned"):
            e.reset(seed)
            out=e.assay(a,mode,.20)
            self.assertEqual(zero["prefix"],out["prefix"])
            self.assertEqual(out["pulse_ticks"],PULSE_TICKS)
            self.assertAlmostEqual(np.linalg.norm(out["pulse_axis_N"]),.20)
            np.testing.assert_array_equal(e.d.xfrc_applied[e.body],np.zeros(6))

    def test_stored_pairs(self):
        self.assertFalse(set(PILOT)&set(FINAL))
        lock=RESULTS/"dose_lock.json"
        results=RESULTS/"test.json"
        if lock.exists() and results.exists():
            assert_pairs(json.loads(results.read_text()),json.loads(lock.read_text())["doses_N"])


if __name__=="__main__":
    unittest.main()
