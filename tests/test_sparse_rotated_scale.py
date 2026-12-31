import unittest
import numpy as np
from robot_grasp.so101 import sparse_rotated_scale as s


class SparseRegionTests(unittest.TestCase):
    def setUp(self):
        self.xy=np.array(list(s.prior.positions()))
        self.pose=(6,-9,12)
        self.w=(s.prior.actual_gap(self.xy,self.pose)>=0)*100.

    def test_clip(self):
        p=np.array([[-1.,0.],[1.,0.],[1.,2.],[-1.,2.]])
        cut=s.clip(p,1,0,0)
        self.assertEqual(len(cut),4)
        self.assertTrue(np.all(cut[:,0]<=0))
        self.assertEqual(len(s.clip(p,0,1,-1)),0)

    def test_brackets_repeat(self):
        reader=s.Reader(self.w,self.w)
        pair=s.bracket(reader,0)
        self.assertIsNotNone(pair)
        self.assertTrue(self.w[pair[0]]>80 and self.w[pair[1]]<20)
        self.assertEqual(reader.calls[-2:],[(pair[0],True),(pair[1],True)])

    def test_finite_budget(self):
        d=s.sparse(self.xy,self.w,self.w)
        self.assertIsNotNone(d["bound"])
        self.assertLessEqual(d["reads"],s.MAX_READS)
        self.assertLess(d["reads"],s.prior.EDGE_READS+s.prior.CORNER_READS)

    def test_uncertainty_conservative(self):
        d=s.sparse(self.xy,self.w,self.w)
        self.assertIsNotNone(d["bound"])
        grid=np.array(list(__import__("itertools").product(range(-50,51),repeat=2)))
        mask=np.all(s.ranges(grid,d["bound"],s.MARGIN)[0]>=0,axis=1)
        self.assertGreater(mask.sum(),0)
        self.assertTrue(np.all(s.prior.actual_gap(grid[mask],self.pose)>=s.MARGIN-1e-10))

    def test_one_flipped_midpoint(self):
        for line in range(12):
            d=s.sparse(self.xy,self.w,self.w,fault_line=line)
            self.assertTrue(d["fault_seen"])
            self.assertIsNone(d["bound"])

    def test_missing_always_fails_closed(self):
        d=s.sparse(self.xy,self.w,self.w,missing=True)
        self.assertIsNone(d["bound"])
        self.assertEqual(d["reads"],1)

    def test_repeat_contradiction(self):
        z=s.Reader(self.w,100-self.w)
        self.assertIsNone(s.bracket(z,0))

    def test_uncertain_corner(self):
        w=self.w.copy()
        w[s.CORNER_IDS[0]]=50.
        d=s.sparse(self.xy,w,self.w)
        self.assertIsNone(d["bound"])

    def test_no_upper_bound_leak(self):
        x=self.xy.copy()
        x[0,0]=np.nan
        self.assertIsNone(s.sparse(x,self.w,self.w)["bound"])

    def test_distinct_cohorts(self):
        self.assertFalse(set(s.SEEDS["dev"])&set(s.SEEDS["holdout"]))
        self.assertEqual(len(s.POSES),16)
        self.assertEqual(len(s.jobs("dev")),24)
        self.assertEqual(len(s.jobs("holdout")),60)


if __name__=="__main__":
    unittest.main()
