import unittest
import numpy as np
from robot_grasp.vision import novel_depth_proposals as n


class NovelDepthTests(unittest.TestCase):
    def test_portable_replay_preserves_decisions_and_digest(self):
        ref = [{"yaw_deg": 1., "width_pass": True, "depth_sha256": "abc"}]
        other = [dict(ref[0], yaw_deg=1. + 2e-13)]
        self.assertFalse(n.replay_matches(other, ref))
        self.assertTrue(n.replay_matches(other, ref, portable=True))
        for change in (dict(width_pass=False), dict(width_pass=1),
                       dict(depth_sha256="xyz"), dict(yaw_deg=1.001)):
            self.assertFalse(n.replay_matches([dict(ref[0], **change)], ref, portable=True))

    def test_disjoint_identities(self):
        self.assertFalse({i.key for i in n.DEV_OBJECTS}&{i.key for i in n.HOLDOUT_OBJECTS})
        self.assertFalse({i.dimensions_mm for i in n.DEV_OBJECTS}&{i.dimensions_mm for i in n.HOLDOUT_OBJECTS})
        self.assertFalse(set(n.DEV)&set(n.HOLDOUT))
        self.assertEqual({i.shape for i in n.HOLDOUT_OBJECTS}-{i.shape for i in n.DEV_OBJECTS},{"cylinder"})

    def test_depth_rejects(self):
        d=np.full((n.PIXELS,n.PIXELS),n.CAM[2],dtype=np.float32)
        self.assertEqual(n.propose(d)["status"],"insufficient_foreground")
        d[160,160]=np.nan
        self.assertEqual(n.propose(d)["status"],"invalid_roi")
        d[160,160]=0
        self.assertEqual(n.propose(d)["status"],"invalid_roi")
        with self.assertRaises(ValueError):
            n.propose(d[:-1])

    def test_width_no_clipping(self):
        pts=np.array([[-.04,-.04],[.04,.04]])
        p=n.candidate(pts,np.zeros(2),.04,0)
        self.assertGreater(p["requested_open_m"],n.MAX_OPEN)
        self.assertFalse(p["width_pass"])
        x=n.HOLDOUT_OBJECTS[0]
        self.assertAlmostEqual(n.true_width(x,30,30),.032)
        self.assertAlmostEqual(n.true_width(x,30,120),.048)
        self.assertAlmostEqual(n.true_width(n.HOLDOUT_OBJECTS[-1],25,76),.048)

    def test_render_shape_and_negative(self):
        import mujoco as mj
        item=n.DEV_OBJECTS[1]
        m=n.scene(item)
        d=mj.MjData(m)
        with mj.Renderer(m,height=n.PIXELS,width=n.PIXELS) as renderer:
            z=n.capture(m,d,renderer,item,5882000)
        r=n.evaluate(z,item,5882000,"clean")["observation"]
        self.assertEqual(r["status"],"proposed")
        self.assertLess(abs(r["top_error_m"]),.001)
        self.assertLess(r["center_error_m"],.002)
        self.assertTrue(r["heading_resolved"])
        self.assertLess(r["heading_error_deg"],3)
        z[144:176,144:176]=np.nan
        self.assertEqual(n.propose(z)["status"],"invalid_roi")


if __name__=="__main__":
    unittest.main()
