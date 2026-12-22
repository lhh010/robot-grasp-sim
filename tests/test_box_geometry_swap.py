import unittest

import numpy as np

from robot_grasp.so101 import box_geometry_swap as g


def candidate(mm, yaw, padded, raw, true, cup=3.):
    return {"offset_mm": mm, "yaw_deg": yaw, "grade": {
        k: {"box_open_mm": v, "box_close_mm": v+.01, "cup_open_mm": cup}
        for k,v in zip(g.GEOMETRIES, (padded,raw,true))}}


class BoxSwapTests(unittest.TestCase):
    def test_unpadding_keeps_center_and_heading(self):
        b = g.depth.Box(.34,.01,.03,.007,.008,.35)
        raw = g.raw_box(b)
        self.assertEqual((raw.x, raw.y, raw.yaw), (b.x,b.y,b.yaw))
        np.testing.assert_allclose([b.upper-raw.upper,b.hx-raw.hx,b.hy-raw.hy], [g.depth.PAD]*3)
        with self.assertRaises(ValueError):
            g.raw_box(g.depth.Box(0,0,0,0,0,0))

    def test_same_gate_independent_selections(self):
        rows = {
            "0,0": candidate(0.,0.,-1.,-.2,.9),
            "3,0": candidate(3.,0.,.7,1.21,1.41),
            "3,-5": candidate(3.,-5.,1.,1.82,1.94),
            "5,0": candidate(5.,0.,2.,2.3,3.1,cup=.9),
        }
        self.assertEqual(g.choose(rows,"padded"), "3,-5")
        self.assertEqual(g.choose(rows,"raw"), "3,0")
        self.assertEqual(g.choose(rows,"true"), "3,0")
        self.assertEqual(g.choose_rejected(rows), "3,-5")

    def test_rejected_isnt_eligible(self):
        rows = {"0,0": candidate(0.,0.,-2.,-1.5,-.5),
                "7,0": candidate(7.,0.,-1.,-.5,.5),
                "7,5": candidate(7.,5.,-2.,.9,2.,cup=.1)}
        self.assertIsNone(g.choose(rows,"true"))
        self.assertEqual(g.choose_rejected(rows),"7,0")
        self.assertEqual([g.margin_band(v) for v in [-.001,0,.999,1]], ["negative","sub_margin","sub_margin","passes"])

    def test_truth_geometry_copy_and_matching_pairs(self):
        c = next(c for c in g.CASES if c.name == "left_near_square")
        env = g.wrist.make_scene(c)
        g.vision.set_fixture(env, c.scene, 5711000)
        b = g.true_box(env)
        est = type("Pose", (), {"x_m":.35,"y_m":0.,"yaw_deg":10.})()
        p = g.gap.scratch_fixture(b,est)
        self.assertEqual(g.pairs(env),g.pairs(p))
        target = g.true_box(p)
        np.testing.assert_allclose([target.x,target.y,target.upper,target.hx,target.hy,target.yaw],
                                   [b.x,b.y,b.upper,b.hx,b.hy,b.yaw], atol=1e-12)

    def test_candidate_digest_includes_trajectory_and_stage(self):
        q = np.zeros((3,5))
        self.assertEqual(g.digest((("approach",q),)), g.digest((("approach",q.copy()),)))
        self.assertNotEqual(g.digest((("approach",q),)),g.digest((("lower",q),)))
        self.assertNotEqual(g.digest((("approach",q),)),g.digest((("approach",q+1),)))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            g.summarize([], "dev")


if __name__ == "__main__":
    unittest.main()
