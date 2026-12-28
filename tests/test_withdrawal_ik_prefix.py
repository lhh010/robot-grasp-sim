import json
from pathlib import Path
import unittest
import numpy as np
from robot_grasp.so101 import withdrawal_ik_prefix as p

class Dummy:
    lead=np.zeros(5);lo=np.full(5,-1.);hi=np.full(5,1.)
    def __init__(self,threshold):self.threshold=threshold;self.points=[]
    def solve(self,xyz,yaw,start):
        self.points.append(np.asarray(xyz).copy())
        if xyz[2]>self.threshold:raise ValueError("IK at dummy")
        q=np.asarray(start).copy();q[:3]=xyz;return q

class PrefixTests(unittest.TestCase):
    def test_original_sampling_prefix_only(self):
        x=np.array([.1,.1,.1]);q=np.r_[x,0.,0.]
        arm=Dummy(.137)
        path,reason,d=p.prefix_geometry(arm,q,x,0,diagnostic=False)
        self.assertIsNone(reason);self.assertEqual(d["failure_index"],8)
        self.assertEqual(d["successful_waypoints"],7)
        self.assertAlmostEqual(d["prefix_height_m"],.035)
        np.testing.assert_allclose(path[-1][:3],[.1,.1,.135])
        self.assertTrue(np.all(path[:,2]<.14))
        self.assertEqual(path.shape,(326,5))
        self.assertEqual(len(arm.points),8)
        self.assertAlmostEqual(d["original_goal_m"][2],.16)

    def test_short_prefix_and_original_success_no_fallback(self):
        x=np.array([.1,.1,.1]);q=np.r_[x,0.,0.]
        self.assertEqual(p.prefix_geometry(Dummy(.114),q,x,0,False)[1],"short_prefix")
        self.assertEqual(p.prefix_geometry(Dummy(.17),q,x,0,False)[1],"original_solved")

    def test_archive(self):
        base=Path("experiments/withdrawal_ik_prefix")
        if not (base/"holdout/summary.json").exists():self.skipTest("archive pending")
        for split in ("dev","holdout"):
            self.assertEqual(p.summarize(p.load(base/split,split)),json.loads((base/split/"summary.json").read_bytes()))
if __name__=="__main__":unittest.main()
