import unittest
import numpy as np
from robot_grasp.so101 import empty_visibility as v


class EmptyVisibilityTests(unittest.TestCase):
    def make(self,mask):
        return mask,np.array([0.,0.,.26]),np.eye(3),36.

    def test_same_invalid_pixels_only_joint_missing(self):
        valid=np.ones((320,320),bool)
        hole=valid.copy();hole[100:180,200:260]=False
        a=v.visibility((0,0),[self.make(hole),self.make(valid)])
        b=v.visibility((0,0),[self.make(hole),self.make(hole)])
        self.assertEqual(a["score"],0.)
        self.assertGreater(b["score"],0.)
        self.assertEqual(b["both_invalid"],b["views"][0]["invalid"])

    def test_disjoint_invalid_pixels_have_no_joint_missing(self):
        a=np.ones((320,320),bool);b=a.copy()
        a[100:140,200:240]=False;b[170:210,200:240]=False
        self.assertEqual(v.visibility((0,0),[self.make(a),self.make(b)])["score"],0.)

    def test_guard_only_empty_and_no_observable_fails_closed(self):
        for status in ("box","unknown_disagreement"):
            opt=(status,object())
            self.assertIs(v.guard(opt,{"score":1.},0.),opt)
        self.assertEqual(v.guard(("empty",None),{"score":.01},.005),("unknown_local_visibility",None))
        self.assertEqual(v.guard(("empty",None),{"score":.005},.005),("empty",None))
        self.assertEqual(v.guard(("empty",None),{"score":None},.005),("unknown_local_visibility",None))

    def test_calibration_matters_and_seed_split(self):
        mask=np.ones((320,320),bool);mask[100:180,200:260]=False
        a=self.make(mask)
        moved=(mask,np.array([.2,0.,.26]),np.eye(3),36.)
        self.assertNotEqual(v.visibility((0,0),[a,a])["score"],v.visibility((0,0),[a,moved])["score"])
        self.assertFalse(set(sum(v.SEEDS.values(),()))&set(sum(v.holes.SEEDS.values(),())))
        with self.assertRaises(ValueError):v.summary([],"dev")

    def test_grid_annulus_and_z(self):
        p=v.points((.1,.2))
        self.assertGreaterEqual(np.min(np.linalg.norm(p[:,:2]-[.1,.2],axis=1)),v.INNER-1e-12)
        self.assertTrue(np.all((p[:,2]>v.holes.Z_BAND[0])&(p[:,2]<v.holes.Z_BAND[1])))
