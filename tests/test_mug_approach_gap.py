import unittest
from unittest.mock import patch
import numpy as np
from robot_grasp.so101 import mug_approach_gap as m


class ApproachGapTests(unittest.TestCase):
    def test_command_is_smooth_bounded_and_no_change_at_start(self):
        for target in m.GAPS:
            a=[m.commanded_gap(target,t) for t in np.linspace(0,1.,500)]
            self.assertEqual(a[0],.064)
            self.assertAlmostEqual(a[-1],target)
            self.assertTrue(np.all(np.diff(a)<=1e-12))

    def test_bigger_feasible_gap_is_preferred(self):
        def inspect(e,path,gap):
            return dict(box_open_mm=2,box_close_mm=2,cup_open_mm=3)
        with patch.object(m,"check_path",inspect):
            self.assertEqual(m.best_narrow(None,{5.:[],0.:[]})[:2],(.058,0.))

    def test_cup_or_box_clearance_can_reject_every_route(self):
        def inspect(e,path,gap):
            return dict(box_open_mm=.5 if gap==.058 else 5,
                        box_close_mm=4,cup_open_mm=.9 if gap<.058 else 8)
        with patch.object(m,"check_path",inspect):
            self.assertEqual(m.best_narrow(None,{5.:[],0.:[]})[:2],(None,None))

    def test_scratch_mug_pose_is_camera_pose_not_hidden_fixture(self):
        box=m.depth.Box(.405,-.15,.034,.007,.006,.4)
        est=m.base.PickEstimate(.402,-.127,23.,0)
        e=m.scratch_fixture(box,est)
        angle=np.deg2rad(23/2)
        np.testing.assert_allclose(e.d.joint("cube_free").qpos,
                                   [.402,-.127,.022,np.cos(angle),0.,0.,np.sin(angle)])
