import unittest
from pathlib import Path
import numpy as np
from robot_grasp.so101 import square_yaw as q

v=q.vision


def frame(width,length,yaw):
    # Generate calibrated synthetic overhead planar patch at 40 mm height.
    i,j=np.indices((v.PIXELS,v.PIXELS))
    d=.22
    xy=np.stack(((j-(v.PIXELS-1)/2)*d/v.FOCAL,
                 ((v.PIXELS-1)/2-i)*d/v.FOCAL),axis=-1)
    r=np.deg2rad(yaw)
    x,y=np.cos(r),np.sin(r)
    keep=(abs(xy@[x,y])<=width/2)&(abs(xy@[-y,x])<=length/2)
    return np.where(keep,d,v.CAM[2]).astype("<f4")


class SquareYawTests(unittest.TestCase):
    def test_equivalent_edges(self):
        for a in (19.,-19.,45.,-45.,0.,90.,-89.9):
            self.assertEqual(q.ordered_axes(a),q.ordered_axes(a+90))
            self.assertEqual(q.ordered_axes(a),q.ordered_axes(a-90))
        self.assertEqual(q.ordered_axes(45),[-45.,45.])
        self.assertEqual(q.ordered_axes(19),[19.,-71.])

    def test_square_opening_rescue(self):
        d=frame(.052,.052,19)
        old=v.propose(d)
        new,fit=q.contour_plan(d,old)
        self.assertFalse(old["heading_resolved"])
        self.assertTrue(fit["triggered"])
        self.assertIsNone(q.selected(old)[1])
        self.assertIsNotNone(q.selected(new)[1])
        self.assertAlmostEqual(q.selected(new)[1]["yaw_deg"],19.,delta=1.)
        self.assertEqual(new["center_m"],old["center_m"])
        self.assertEqual(new["plans"]["fixed"],old["plans"]["fixed"])
        self.assertEqual(new["top_m"],old["top_m"])

    def test_axis_aligned_and_resolved_unchanged(self):
        for args in ((.052,.052,0),(.052,.03,23)):
            d=frame(*args)
            old=v.propose(d)
            new,fit=q.contour_plan(d,old)
            self.assertIs(new,old)
            self.assertFalse(fit["triggered"])

    def test_disk_and_invalid_unchanged(self):
        i,j=np.indices((v.PIXELS,v.PIXELS))
        d=np.where((i-159.6)**2+(j-159.1)**2<45**2,.22,.26).astype("<f4")
        for depth in (d,np.full_like(d,.26),np.full_like(d,np.nan)):
            old=v.propose(depth)
            new,fit=q.contour_plan(depth,old)
            self.assertIs(new,old)
            self.assertFalse(fit["triggered"])

    def test_wide_square_still_rejected(self):
        d=frame(.068,.068,20)
        old=v.propose(d)
        new,fit=q.contour_plan(d,old)
        self.assertTrue(fit["triggered"])
        self.assertIsNone(q.selected(new)[1])

    def test_minimum_rectangle_equivariance(self):
        d=np.array([[-1,-1],[-1,1],[1,1],[1,-1],[0,0]],float)
        a=np.deg2rad(20)
        d=d@[[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]]
        f=q.minimum_rectangle(d)
        self.assertAlmostEqual(f["area_m2"],4)
        self.assertAlmostEqual(f["yaw_deg"],20)
        self.assertEqual(f,q.minimum_rectangle(d[::-1]))

    def test_identity_split(self):
        self.assertTrue(set(q.DIMS["dev"]).isdisjoint(q.DIMS["holdout"]))
        self.assertTrue(set(q.SEEDS["dev"]).isdisjoint(q.SEEDS["holdout"]))

    def test_tolerance_does_not_hide_candidate_changes(self):
        v=dict(anisotropy=1.,area_ratio=.8,rectangle=dict(area_m2=.001,yaw_deg=15.))
        self.assertTrue(q.matches_archive(v,dict(v,anisotropy=1.+4e-15)))
        self.assertFalse(q.matches_archive(v,dict(v,area_ratio=.8+1e-10)))
        self.assertFalse(q.matches_archive(v,dict(v,rectangle=dict(v["rectangle"],yaw_deg=15.+5e-15))))
        self.assertFalse(q.matches_archive(v,dict(v,area_ratio=float("nan"))))

    def test_archives(self):
        root=Path("experiments/square_depth_yaw")
        for split in q.DIMS:
            if not (root/split/"summary.json").exists():
                self.skipTest("experiment collection pending")
            import json
            saved=json.loads((root/split/"summary.json").read_text())
            self.assertEqual(q.summarize(root/split,split),saved)
