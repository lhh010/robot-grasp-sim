import unittest

import mujoco as mj
import numpy as np

from robot_grasp.so101 import novel_retention as n
from robot_grasp.vision import novel_depth_proposals as vision


class NovelRetentionTests(unittest.TestCase):
    def test_incomplete_historical_replay(self):
        with self.assertRaisesRegex(ValueError, "cohort"):
            n.integrity([], "replay")
        with self.assertRaisesRegex(ValueError, "parity"):
            n.integrity([{"parity": False}], "replay")

    def test_normal_projection_is_order_invariant(self):
        for inward in (np.array([0.,1.,0.]), np.array([0.,-1.,0.])):
            self.assertEqual(n.toward_object(inward,False,inward),1.)
            self.assertEqual(n.toward_object(-inward,True,inward),1.)
            self.assertEqual(n.toward_object(np.array([0.,0.,1.]),False,inward),0.)
            self.assertEqual(n.toward_object(-inward,False,inward),-1.)

    def test_moving_jaw_two_clocks(self):
        e=n.Observed(vision.Fixture("clock_control","box",(44,30,18)))
        m,d=e.m,e.d
        d.qpos[:e.arm.n]=e.config.home
        d.qpos[e.arm.jaws]=.022*e.signs
        d.qvel[e.dofs]=.05*e.signs
        d.joint("cube_free").qpos[:]=[.39,-.12,.011,1.,0.,0.,0.]
        mj.mj_forward(m,d)
        pos=d.xpos[e.arm.fingers].copy()
        q=d.qpos[e.arm.jaws].copy()
        t=d.time
        e.arm.step(np.array(e.config.home),np.zeros(e.arm.n),2.)
        self.assertAlmostEqual(d.time-t,.002)
        self.assertGreater(np.linalg.norm(d.qpos[e.arm.jaws]-q),1e-6)
        np.testing.assert_allclose(d.xpos[e.arm.fingers],pos,atol=1e-12,rtol=0.)
        scratch=mj.MjData(m)
        scratch.qpos[:]=d.qpos
        mj.mj_kinematics(m,scratch)
        self.assertGreater(np.linalg.norm(scratch.xpos[e.arm.fingers]-pos),1e-6)
        np.testing.assert_array_equal(d.ctrl[e.arm.n:],[2.,2.])

    def test_cohort_identity_split(self):
        self.assertTrue(set(n.SEEDS["dev"]).isdisjoint(n.SEEDS["holdout"]))
        self.assertEqual(len(n.items("holdout"))*len(n.SEEDS["holdout"]),60)
        self.assertTrue(set(i.dimensions_mm for i in n.items("dev")).isdisjoint(
            i.dimensions_mm for i in n.items("holdout")))
        self.assertEqual({i.dimensions_mm[2] for i in n.items("holdout")},{18})
