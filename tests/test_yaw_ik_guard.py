import unittest

import numpy as np

from robot_grasp.so101 import yaw_ik_guard as guard


class GuardTests(unittest.TestCase):
    def test_router_does_not_reach_past_ik(self):
        a, b = [0.,0.,0.,0.], [.2,0.,0.,0.]
        yes, no = {"reachable":True}, {"reachable":False}
        for base_plan, adjustment, expected, route in (
                (yes,yes,b,"adjusted"),(no,yes,b,"adjusted"),
                (yes,no,a,"base_fallback"),(no,no,a,"both_infeasible")):
            action, tag = guard.choose(a,b,base_plan,adjustment)
            self.assertIs(action, expected)
            self.assertEqual(tag, route)

    def test_real_preflight_does_not_move_physics_data(self):
        trial = guard.ct.ContinuousTrial("so101","cube")
        trial.reset(guard.DEV_SEED, True)
        q = trial.d.qpos.copy()
        v = trial.d.qvel.copy()
        ctrl = trial.d.ctrl.copy()
        info = guard.probe(trial,guard.DEV_SEED,[0.,0.,0.,0.])
        self.assertTrue(info["reachable"])
        self.assertEqual(tuple(info["completed"]),guard.STAGES)
        self.assertEqual(trial.d.time,0.)
        for observed, expected in ((trial.d.qpos,q),(trial.d.qvel,v),(trial.d.ctrl,ctrl)):
            np.testing.assert_array_equal(observed,expected)

    def test_expected_preexisting_ik_pair_is_detected(self):
        weights,fits = guard.inputs()
        for item in ("ball","egg"):
            trial = guard.ct.ContinuousTrial("so101",item)
            trial.reset(guard.DEV_SEED,True)
            obs = trial.observe()
            ctx = guard.ct.context("so101",item,obs["pick_xy_m"],obs["yaw_deg"])
            mode = "yaw_nopose_2"
            base = guard.ct.infer(ctx,weights,mode)
            adjusted,_ = guard.yaw.adjust(ctx,item,base,fits[2],weights["source"],weights[mode])
            self.assertTrue(guard.probe(trial,guard.DEV_SEED,base)["reachable"])
            self.assertFalse(guard.probe(trial,guard.DEV_SEED,adjusted)["reachable"])

    def test_unrelated_value_error_is_not_caught(self):
        trial = guard.ct.ContinuousTrial("so101","cube")
        def malformed():
            raise ValueError("unexpected geometry error")
        trial.plan = malformed
        with self.assertRaisesRegex(ValueError,"unexpected geometry error"):
            guard.probe(trial,guard.DEV_SEED,[0.,0.,0.,0.])

    def test_holdout_is_disjoint(self):
        ct = guard.ct
        used = set().union(ct.SUPPORT_SEEDS,ct.SOURCE_SEEDS,ct.TEST,ct.FRESH_SEEDS,
                           guard.yaw.baseline.TRAIN,guard.yaw.SEEDS,
                           *(range(s,s+12) for s in (5530100,5540100,5550100,5560100)))
        self.assertTrue(used.isdisjoint(guard.SEEDS))
        self.assertNotIn(guard.DEV_SEED,guard.SEEDS)
