import unittest
import mujoco as mj
import numpy as np
from robot_grasp.so101 import mug_grasp_offset as exp


class OffsetTests(unittest.TestCase):
    def setUp(self):
        self.est=exp.base.PickEstimate(.39,-.12,0.,0)
        self.box=exp.depth.Box(.39,-.16,.03,.006,.006,0.)

    def test_offset_uses_camera_relative_direction(self):
        np.testing.assert_allclose(exp.away(self.est,self.box,5.),(0.,.005))
        b=exp.depth.Box(.39,-.08,.03,.006,.006,0.)
        np.testing.assert_allclose(exp.away(self.est,b,5.),(0.,-.005))

    def test_out_of_bounds_rejected(self):
        with self.assertRaises(ValueError):
            exp.away(self.est,self.box,8.)

    def test_fixed_observation_and_place_with_translated_lower(self):
        e=exp.gap.scratch_fixture(self.box,self.est)
        e.action=exp.decode([0.,0.,0.,-1.])
        zero=dict(exp.Trial.plan(e))
        shift=dict(exp.Trial.plan(e,pick_shift=exp.away(self.est,self.box,5.)))
        def xy(q):
            e.d.qpos[:e.arm.n]=q
            mj.mj_kinematics(e.m,e.d)
            return (e.d.xpos[e.arm.hand]+e.d.xmat[e.arm.hand].reshape(3,3)@e.arm.tcp)[:2].copy()
        np.testing.assert_allclose(xy(shift["lower"][-1])-xy(zero["lower"][-1]),[0.,.005],atol=.00005)
        np.testing.assert_allclose(xy(shift["place"][-1]),xy(zero["place"][-1]),atol=.00005)
        self.assertEqual(e.pick_pose(),((.39,-.12),0.))
