import unittest

import numpy as np

from robot_grasp.so101 import mug_depth_obstacles as m


class DepthObstacleTests(unittest.TestCase):
    def test_isolated_rotated_tabletop_box(self):
        a,b=np.meshgrid(np.linspace(-.008,.008,31),np.linspace(-.0045,.0045,19))
        ang=.43
        c,s=np.cos(ang),np.sin(ang)
        top=np.c_[(a*c-b*s).ravel()+.405,(a*s+b*c).ravel()-.15,np.full(a.size,.032)]
        box=m.fit_top(top)
        self.assertIsNotNone(box)
        self.assertAlmostEqual(box.x,.405,places=5)
        self.assertAlmostEqual(box.y,-.15,places=5)
        self.assertAlmostEqual(box.upper,.032+m.PAD,places=5)
        self.assertTrue(np.allclose(sorted((box.hx,box.hy)),[.0045+m.PAD,.008+m.PAD],atol=.0001))

    def test_sparse_or_linear_fragments_do_not_make_boxes(self):
        p=np.c_[np.linspace(0,.017,80),np.zeros(80),np.full(80,.03)]
        self.assertIsNone(m.fit_top(p))
        self.assertIsNone(m.fit_top(p[:8]))

    def test_unknown_is_not_empty(self):
        box=m.Box(.40,-.14,.03,.008,.004,.4)
        self.assertEqual(m.fuse_obstacle(("empty",None),("empty",None)),("empty",None))
        self.assertEqual(m.fuse_obstacle(("empty",None),("unknown_fov",None))[0],"unknown_disagreement")
        self.assertEqual(m.fuse_obstacle(("box",box),("empty",None))[0],"unknown_disagreement")

    def test_two_view_consistency_uses_geometry_not_parameter_order(self):
        box=m.Box(.40,-.14,.03,.008,.004,.4)
        alt=m.Box(.40,-.14,.03,.004,.008,.4+np.pi/2)
        off=m.Box(.405,-.14,.03,.004,.008,.4+np.pi/2)
        self.assertEqual(m.fuse_obstacle(("box",box),("box",alt)),("box",box))
        self.assertEqual(m.fuse_obstacle(("box",box),("box",off))[0],"unknown_fit_disagreement")

    def test_scratch_obstacle_built_from_fit(self):
        box=m.Box(.401,-.141,.030,.009,.006,.53)
        pose=m.base.PickEstimate(.39,-.12,0.,0)
        e=m.estimated_fixture(box,pose)
        g=next(iter(e.neighbor))
        i=e.m.body("neighbor").mocapid[0]
        np.testing.assert_allclose(e.m.geom_size[g],[box.hx,box.hy,box.upper/2])
        np.testing.assert_allclose(e.d.mocap_pos[i],[box.x,box.y,box.upper/2])
        self.assertEqual(e.pick_pose(),((pose.x_m,pose.y_m),pose.yaw_deg))
