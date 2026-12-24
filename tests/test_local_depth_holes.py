import unittest
import numpy as np
from robot_grasp.so101 import local_depth_holes as h


class LocalDepthHoleTests(unittest.TestCase):
    def test_missing_mode_or_duplicate_camera(self):
        modes = {"clean": {"views": [{"camera": c} for c in h.depth.CAMERA_NAMES]}}
        with self.assertRaisesRegex(ValueError, "mode manifest"):
            h.check_modes(modes, ("clean", "44_both"))
        modes["clean"]["views"][1] = modes["clean"]["views"][0]
        with self.assertRaisesRegex(ValueError, "camera manifest"):
            h.check_modes(modes, ("clean",))

    def test_missing_cups_cannot_admit_holdout(self):
        rows = [dict(case=c.name, seed=s, missing_cup=True, arm_steps=0)
                for c in h.swap.CASES for s in h.SEEDS["dev"]]
        self.assertFalse(h.summarize(rows, "dev")["admit_holdout"])

    def test_even_square_and_border(self):
        for side in h.SIDES:
            for center in ([160,160],[0,319]):
                mask,bounds=h.square_mask(center,side)
                self.assertEqual(mask.sum(),side*side)
                self.assertLess(mask.mean(),.04)
                self.assertEqual(bounds[2]-bounds[0],side)

    def test_both_view_projection_uses_calibration(self):
        b=h.depth.Box(.015,.005,.032,.006,.006,0.)
        a=h.projected_center(b,np.array([0,0,.26]),np.eye(3),36.)
        c=h.projected_center(b,np.array([.01,0,.26]),np.eye(3),36.)
        self.assertGreater(a[1],c[1])
        self.assertLess(a[0],(h.N-1)/2)

    def test_relevant_ray_membership_without_measured_depth(self):
        region=h.relevant_rays((0.,0.),np.array([0,0,.26]),np.eye(3),36.)
        self.assertTrue(region[h.N//2,h.N//2])
        self.assertFalse(region[0,0])
        depth=np.full((h.N,h.N),.26)
        depth[h.N//2,h.N//2]=np.nan
        self.assertEqual((region & ~np.isfinite(depth)).sum(),1)

    def test_protrusion_orientation_and_truth_labels(self):
        truth=h.depth.Box(0.,0.,.032,.006,.006,.5)
        padded=h.depth.Box(0.,0.,.033,.007,.007,.5)
        small=h.depth.Box(0.,0.,.029,.004,.006,.5)
        self.assertAlmostEqual(h.protrusion(padded,truth),0.)
        self.assertAlmostEqual(h.protrusion(small,truth),3.)
        self.assertEqual(h.classify(("box",small),truth)["label"],"underfit")
        self.assertEqual(h.classify(("empty",None),truth)["label"],"false_empty")
        self.assertEqual(h.classify(("empty",None),None)["label"],"empty")

    def test_box_pixel_truth_only_and_table_excluded(self):
        truth=h.depth.Box(0.,0.,.032,.006,.006,0.)
        world=np.array([[[0,0,.032],[0,0,0],[.02,0,.032],[np.nan,np.nan,np.nan]]])
        np.testing.assert_array_equal(h.visible_box(world,truth),[[True,False,False,False]])

    def test_seed_cohort(self):
        self.assertFalse(set(h.SEEDS["dev"])&set(h.SEEDS["holdout"]))
        with self.assertRaises(ValueError):h.summarize([],"dev")
