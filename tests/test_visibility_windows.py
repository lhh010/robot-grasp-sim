import unittest
import numpy as np
from robot_grasp.so101 import visibility_windows as w


class WindowTests(unittest.TestCase):
    def test_direct_enumeration(self):
        p=w.vis.points(np.zeros(3))
        xy=np.rint(1000*p[:,:2]).astype(int)
        rng=np.random.default_rng(21)
        joint=rng.random(len(p))>.2
        blind=joint&(rng.random(len(p))<.15)
        candidates=[]
        for x in w.CENTERS:
            for y in w.CENTERS:
                inside=(xy[:,0]>=x-10)&(xy[:,0]<x+10)&(xy[:,1]>=y-10)&(xy[:,1]<y+10)
                n,j,b=int(inside.sum()),int((inside&joint).sum()),int((inside&blind).sum())
                if j>=500 and 2*j>=n:
                    candidates.append((b/j,[x,y],n,j,b))
        best=max(candidates,key=lambda x:x[0])
        result=w.window_score(xy,joint,blind)
        self.assertEqual(result["score"],best[0])
        self.assertEqual(result["eligible_windows"],len(candidates))
        self.assertEqual(result["winner"],dict(center_mm=best[1],possible=best[2],joint=best[3],missing=best[4]))

    def test_overlapping_recovers_corner(self):
        axis=np.arange(-68,70,2)
        xy=np.array([(x,y) for x in axis for y in axis])
        joint=np.ones(len(xy),bool)
        mid=np.all((xy>=-4)&(xy<4),axis=1)
        cross=np.all((xy>=6)&(xy<14),axis=1)
        self.assertEqual(w.window_score(xy,joint,mid,min_joint=100)["score"],.16)
        self.assertEqual(w.window_score(xy,joint,cross,min_joint=100)["score"],.16)
        disjoint=w.window_score(xy,joint,cross,centers=tuple(range(-60,61,20)),min_joint=100)
        self.assertEqual(disjoint["score"],.04)

    def test_support_and_exclusion(self):
        xy=np.repeat(np.array([(x,y) for x in range(-8,10,2) for y in range(-8,10,2)]),10,axis=0)
        # Sparse actual ROI: 810 retained (not nominal 1000), 500 jointly in frame qualifies.
        joint=np.arange(len(xy))<500
        local=w.window_score(xy,joint,joint,centers=(0,))
        self.assertEqual(local["winner"],dict(center_mm=[0,0],possible=810,joint=500,missing=500))
        joint=np.arange(len(xy))<499
        self.assertIsNone(w.window_score(xy,joint,joint,centers=(0,))["score"])
        xy=np.repeat(xy,2,axis=0);joint=np.arange(len(xy))<500
        self.assertIsNone(w.window_score(xy,joint,joint,centers=(0,))["score"])

    def test_unsupported_and_guard_invariance(self):
        self.assertEqual(w.label_after("empty",None,.5),"unknown")
        self.assertEqual(w.label_after("false_empty",.5,.5),"false_empty")
        self.assertEqual(w.label_after("false_empty",.51,.5),"unknown")
        for label in ("unknown","box","underfit"):
            self.assertEqual(w.label_after(label,1.,0.),label)

    def test_global_parity(self):
        center=np.zeros(3)
        valid=np.ones((160,160),bool)
        valid[60:100,60:100]=False
        views=[(valid,np.array([0.,0.,.4]),np.eye(3),60.)]*2
        a=w.vis.visibility(center,views)
        b=w.observation(center,views,w.vis.visibility)
        self.assertTrue(b.pop("global_parity"))
        local=b.pop("local")
        self.assertEqual(a,b)
        self.assertGreater(local["eligible_windows"],0)
        self.assertGreater(local["score"],0)

    def test_zero_missing_no_joint(self):
        xy=np.array([[0,0]])
        j=np.zeros(1,bool)
        r=w.window_score(xy,j,j)
        self.assertIsNone(r["score"])
        self.assertIsNone(r["winner"])
        self.assertEqual(r["eligible_windows"],0)


if __name__=="__main__":
    unittest.main()
