import unittest

import mujoco as mj
import numpy as np

from robot_grasp.so101.mug_handle_association import RimObservation
from robot_grasp.so101 import mug_two_view as v


class TwoView(unittest.TestCase):
    def test_secondary_only_needs_associated_center_and_radius(self):
        candidate = RimObservation((.39,-.12),.017,10.,None)
        partial = RimObservation((.39,-.12),.017,None,"no rim-linked handle")
        self.assertEqual(v.fuse(partial,candidate).yaw_deg,10.)
        self.assertIsNone(v.fuse(None,candidate).yaw_deg)
        self.assertIsNone(v.fuse(RimObservation((.398,-.12),.017,None,
                                               partial.reason),candidate).yaw_deg)
        self.assertIsNone(v.fuse(RimObservation(partial.xy_m,.021,None,
                                               partial.reason),candidate).yaw_deg)
        self.assertIsNone(v.fuse(RimObservation(partial.xy_m,.017,None,
                                               "ambiguous rim-linked direction"),candidate).yaw_deg)

    def test_yaw_agreement_wrap_and_conflict(self):
        def pose(yaw):
            return RimObservation((.39,-.12),.017,yaw,None)
        self.assertAlmostEqual(abs(v.fuse(pose(-179.),pose(179.)).yaw_deg),180.)
        self.assertIsNone(v.fuse(pose(9.),pose(-15.)).yaw_deg)
        self.assertEqual(v.fuse(pose(9.),None).yaw_deg,9.)

    def test_world_rotation_and_reconstructed_markers(self):
        R=v.camera_rotation()
        np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(R),1.)
        c=v.DEV[1].scene
        e=v.make_scene(c)
        v.set_fixture(e,c,5270100)
        q=e.d.qpos.copy()
        i=e.m.camera(v.VIEW).id
        np.testing.assert_allclose(e.d.cam_xmat[i].reshape(3,3),R,atol=1e-12)
        with mj.Renderer(e.m,v.PIXELS,v.PIXELS) as renderer:
            _, xyz=v.render(e,renderer,v.VIEW)
        # The bench's detached development box is a calibration marker only.
        b=e.d.mocap_pos[e.m.body("neighbor").mocapid[0]]
        targets=np.array([(.348,-.138,0.),(*b[:2],2*b[2])])
        proj=(targets-e.d.cam_xpos[i])@R
        focal=v.PIXELS/(2*np.tan(np.deg2rad(v.FOV/2)))
        pix=(v.PIXELS-1)/2
        cxy=np.rint(np.stack((pix+focal*proj[:,0]/(-proj[:,2]),
                             pix-focal*proj[:,1]/(-proj[:,2])),axis=1)).astype(int)
        for (u,w),target in zip(cxy,targets):
            self.assertLess(np.linalg.norm(xyz[w,u]-target),.001)
            self.assertAlmostEqual(xyz[w,u,2],target[2],places=5)
        np.testing.assert_array_equal(q,e.d.qpos)
        self.assertEqual(e.d.time,0.)

    def test_separate_seeds_and_retained_legacy_overhead_path(self):
        self.assertTrue(set(v.SPLITS["development"][0]).isdisjoint(v.SPLITS["holdout"][0]))
        pair=v.DEV[0]
        e=v.make_scene(pair.scene)
        with mj.Renderer(e.m,v.PIXELS,v.PIXELS) as renderer:
            v.set_fixture(e,pair.scene,5270100)
            dep, xyz=v.render(e,renderer,v.CAMERA)
        a=v.prior.estimate_associated(dep)
        b=v.prior.estimate_associated(dep,world_xyz=xyz)
        np.testing.assert_allclose(a.xy_m,b.xy_m,atol=1e-8)
        self.assertAlmostEqual(a.yaw_deg,b.yaw_deg,places=5)
