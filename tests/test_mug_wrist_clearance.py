"""Contracts for the opt-in oracle lane, not a hardware safety guarantee."""
import unittest
import numpy as np
from robot_grasp.so101 import mug_wrist_clearance as exp
from robot_grasp.robots.continuous_control import decode


class ClearanceTests(unittest.TestCase):
    def test_retains_feasible_stock(self):
        self.assertEqual(exp.select({0.: 1., -5.: 7., 5.: 9.}), 0.)

    def test_uses_both_signs_and_bounded_smallest_change(self):
        self.assertEqual(exp.select({0.: 0.9, -5.: 3., 5.: 1.1, 10.: 8.}), -5.)
        self.assertEqual(exp.select({0.: 0.9, -5.: 1.1, 5.: 3., 10.: 8.}), 5.)

    def test_abstains_on_ik_missing_or_low_clearance(self):
        self.assertIsNone(exp.select({0.: None, -5.: -0.2, 5.: 0.99}))
        self.assertIsNone(exp.select({}))

    def test_changes_wrist_only(self):
        env=exp.make_scene(exp.CASES[0])
        exp.base.vision.set_fixture(env,exp.CASES[0].scene,exp.DEV[0])
        env.visual=True
        env.estimate=exp.base.PickEstimate(.39,-.12,10.,0)
        env.action=decode(np.array([.2,.1,.1,-1.]))
        h,yaw,off=env.grasp_geometry()
        env.wrist_deg=5.
        hn,yawn,offn=env.grasp_geometry()
        self.assertEqual((h,off),(hn,offn))
        self.assertEqual(yawn-yaw,5.)

    def test_no_box_keeps_stock_without_ik_preflight(self):
        env=exp.make_scene(exp.CASES[0])
        exp.base.vision.set_fixture(env,exp.CASES[0].scene,exp.DEV[0])
        scores,paths=exp.analyze(env,None)
        self.assertEqual(set(scores),{0.})
        self.assertEqual(paths,{})
