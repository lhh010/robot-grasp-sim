import unittest
import numpy as np
from robot_grasp.so101 import depth_provenance as p


class ProvenanceTests(unittest.TestCase):
    def test_no_return_before_deprojection(self):
        a=p.normalize_depth([0,1000,-2,np.nan,np.inf,-np.inf],.001)
        np.testing.assert_equal(a,[np.nan,1,np.nan,np.nan,np.nan,np.nan])
        with self.assertRaises(ValueError):p.normalize_depth([1],0.)
        self.assertTrue(np.isnan(p.normalize_depth([1e308],10.)[0]))

    def test_raw_sidecar_only_measured(self):
        world=np.zeros((2,3,3));world[0,0,0]=np.nan
        raw=np.ones((2,3),bool);raw[1,1]=False
        valid=p.measured_validity(world,raw)
        self.assertFalse(valid[0,0]);self.assertFalse(valid[1,1])
        self.assertEqual(valid.sum(),4)
        self.assertIsNone(p.measured_validity(world,None))
        with self.assertRaises(ValueError):p.measured_validity(world,np.ones((2,3),int))
        with self.assertRaises(ValueError):p.measured_validity(world,np.ones((3,2),bool))

    def test_projected_background_fill_is_on_pixel_ray(self):
        world=np.ones((20,20,3));mask=np.zeros((20,20),bool);mask[3:8,8:13]=True
        pos=np.array([0.,0.,.4]);mat=np.eye(3)
        filled,n=p.tabletop_fill(world,mask,pos,mat,60.)
        self.assertEqual(n,25);np.testing.assert_array_equal(filled[~mask],world[~mask])
        self.assertTrue((filled[mask,2]==0).all())
        r,c,ok=p.vis.projected_indices(filled[mask],pos,mat,60.,mask.shape)
        self.assertTrue(ok.all());np.testing.assert_array_equal(r,np.nonzero(mask)[0])
        np.testing.assert_array_equal(c,np.nonzero(mask)[1])
        self.assertTrue((world==1).all())

    def test_unreachable_background_stays_missing(self):
        world=np.ones((3,3,3));mask=np.ones((3,3),bool)
        filled,n=p.tabletop_fill(world,mask,np.array([0.,0.,.4]),np.diag([1.,-1.,-1.]),60.)
        self.assertEqual(n,0);self.assertTrue(np.isnan(filled).all())

    def test_equal_processed_frame_raw_mask_controls_guard(self):
        center=np.zeros(2);pos=np.array([0.,0.,.4]);mat=np.eye(3)
        world=np.ones((160,160,3));measured=np.ones((160,160),bool)
        measured[45:115,45:115]=False
        opt=("empty",None)
        a,score=p.provenance_guard(opt,center,[(world,measured,pos,mat,60.)]*2)
        b,finite=p.provenance_guard(opt,center,[(world,np.ones_like(measured),pos,mat,60.)]*2)
        self.assertEqual(a[0],"unknown_local_visibility")
        self.assertGreater(score["score"],.02)
        self.assertEqual(b,opt);self.assertEqual(finite["score"],0.)
        self.assertEqual(p.provenance_guard(opt,center,[(world,None,pos,mat,60.)]*2),
                         (("unknown_provenance",None),None))
        self.assertEqual(p.provenance_guard(("box","fit"),center,[(world,measured,pos,mat,60.)]*2)[0],
                         ("box","fit"))

    def test_incomplete_cohort_rejected(self):
        with self.assertRaises(ValueError):p.summary([],"dev")


if __name__=="__main__":unittest.main()
