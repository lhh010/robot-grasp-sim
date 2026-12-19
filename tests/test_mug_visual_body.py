import unittest
from unittest.mock import patch
import numpy as np
from robot_grasp.robots.continuous_control import decode
from robot_grasp.so101 import mug_visual_body as v
from robot_grasp.so101.mug_rgbd_planning import NoEstimate, PickEstimate


class VisualBody(unittest.TestCase):
    def test_center_only_abstention_and_shared_geometry_input(self):
        self.assertTrue(set(v.DEVELOPMENT).isdisjoint(v.HOLDOUT))
        image={"primary":dict(xy_m=[.39,-.11],yaw_deg=None,reason="missing seam"),
               "secondary":dict(xy_m=[.392,-.11],yaw_deg=25.,reason=None)}
        self.assertEqual(v.estimate_for("primary",image),(None,"missing seam"))
        a,_=v.estimate_for("fixed_zero",image)
        b,_=v.estimate_for("fixed_side_yaw",image)
        self.assertEqual((a.x_m,a.y_m,a.yaw_deg),(.39,-.11,0.))
        self.assertEqual((b.x_m,b.y_m,b.yaw_deg),(.39,-.11,25.))
        image["primary"]["xy_m"]=None
        self.assertEqual(v.estimate_for("fixed_zero",image),(None,"center absent"))

    def test_fixed_plan_uses_bound_pose_without_hidden_yaw_or_action_offset(self):
        c=v.CASES[0]
        e=v.make_scene(c)
        v.vision.set_fixture(e,c.scene,v.DEVELOPMENT[0])
        e.action=decode([1.,1.,1.,1.])
        e.visual=e.fixed_geometry=True
        with self.assertRaises(NoEstimate):
            e.grasp_geometry()
        e.estimate=PickEstimate(.391,-.119,0.,0)
        e.yaw=24.
        wanted=[]
        def solve(pt,theta,q):
            wanted.append((*pt,theta))
            return np.array(q)
        with patch.object(e.arm,"solve",side_effect=solve):
            list(e.plan())
        self.assertGreater(len(wanted),2)
        self.assertTrue(all(w[3]==0. for w in wanted))
        np.testing.assert_allclose(wanted[0][:2],[.391,-.119])
        self.assertAlmostEqual(min(w[2] for w in wanted),.021)

    def test_fixture_excludes_initial_cup_neighbor_penetration(self):
        c=v.CASES[-1]
        e=v.make_scene(c)
        v.vision.set_fixture(e,c.scene,v.DEVELOPMENT[0])
        self.assertGreater(e.initial_gap_mm(),10.)
        old=next(c for c in v.vision.HOLDOUT if c.name=="projected_edge")
        e=v.make_scene(old)
        v.vision.set_fixture(e,old.scene,v.DEVELOPMENT[0])
        self.assertLess(e.initial_gap_mm(),v.MIN_INITIAL_MM)
