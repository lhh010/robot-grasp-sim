"""Regression checks for compliant finger kinematics and staged PPO."""
import unittest
import numpy as np
from robot_grasp.mug.mug_flex import Flexible, episode
from robot_grasp.mug.mug_flex_ppo import TEST, TRAIN, rewards, softmax
from robot_grasp.mug.mug_thread import Threading


class FlexTests(unittest.TestCase):
    def test_extra_joints_are_not_jaws(self):
        env = Flexible(.98)
        env.reset()
        self.assertEqual(set(env.slide).intersection(env.jaw_q),set())
        np.testing.assert_allclose(env.d.qpos[env.jaw_q],.04)
        np.testing.assert_allclose(env.d.qpos[env.slide],0.)
        self.assertEqual(env.contact_owner[env.pin],env.ids[0])
        self.assertNotEqual(env.m.geom_bodyid[env.pin],env.ids[0])
        self.assertTrue(env.m.geom_contype[env.pin])
        rigid = Threading(.98)
        self.assertEqual(env.m.neq,rigid.m.neq)
        self.assertEqual(env.m.nq,rigid.m.nq+3)
        self.assertEqual(rigid.jaw_q,[7,8])

    def test_preview_and_return_spring(self):
        env = Flexible(1.)
        env.depth,env.radial = 13.,-.002
        env.preview(env.ik,"close",.028,.021,1.)
        np.testing.assert_allclose(env.ik.qpos[env.slide],[.013,0.,-.002])
        for name in ("extend","support","float"):
            joint = env.m.joint(name)
            self.assertGreater(joint.stiffness[0],0.)
            self.assertGreater(env.m.dof_damping[joint.dofadr[0]],0.)

    def test_rewards_do_not_reward_early_loss(self):
        r = dict(history=[0]*4,raised=True,loaded=True,loaded_ms=100,retracted=True,
                 release_peak=.6,success=True,damage=False,stage="retreat",reason="pass",duration=14)
        slip = dict(r,success=False,loaded=False,loaded_ms=0,history=[0]*2,reason="slip",duration=6)
        broken = dict(r,success=False,damage=True,stage="release",reason="damage")
        self.assertLess(rewards(slip).sum(),0)
        self.assertLess(rewards(broken).sum(),0)
        self.assertGreater(rewards(r).sum(),0)
        self.assertFalse({s for s,_ in TRAIN}&{s for s,_ in TEST})

    def test_sequential_physical_decisions(self):
        from robot_grasp.household.household_learning import reset_scene
        from robot_grasp.household.mug_grasp_samples import MUG
        env = Flexible(1.04)
        center,yaw = reset_scene(env,MUG,2280002,1.04)
        before = env.d.qpos.copy()
        stages = []
        def decide(k,x):
            self.assertTrue(np.isfinite(x).all())
            self.assertEqual(len(x),9)
            stages.append(k)
            return 1
        result = episode(env,2280002,(center,yaw,1.04),decide)
        self.assertEqual(stages,list(range(len(stages))))
        self.assertGreaterEqual(len(stages),2)
        self.assertGreater(result["stroke_mm"],10.)
        self.assertTrue(result["through"])
        self.assertFalse(np.allclose(before,env.d.qpos))
        self.assertAlmostEqual(softmax(np.array([500.,600.,700.])).sum(),1.)

    def test_relief_is_bounded_and_limited_to_placement(self):
        from unittest.mock import patch
        from robot_grasp.mug.mug_flex import PressureRelief
        e = PressureRelief.__new__(PressureRelief)
        e.force = np.array([.74,.46])
        with patch.object(Flexible,"grip",return_value=60.):
            e.phase = "carry"
            self.assertEqual(e.grip(),60.)
            e.phase = "place"
            self.assertEqual(e.grip(),63.)
            e.phase = "release"
            e.force[:] = .54
            self.assertEqual(e.grip(),60.)

    def test_ppo_records_match_saved_model(self):
        from robot_grasp.mug.mug_flex_report import ROOT, read, verify
        verify(read(ROOT/"train.jsonl"),[r for r in read(ROOT/"test.jsonl") if r["policy"]=="ppo"])
