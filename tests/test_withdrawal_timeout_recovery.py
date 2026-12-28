import json
from pathlib import Path
import unittest
import numpy as np
from robot_grasp.so101 import withdrawal_timeout_recovery as r

class Dummy:
    lead=np.zeros(5);lo=np.full(5,-1.);hi=np.full(5,1.)
    def solve(self,xyz,yaw,start):
        q=np.asarray(start).copy();q[:3]=xyz;return q

class RecoveryTests(unittest.TestCase):
    def test_original_endpoint_short_remainder(self):
        xyz=np.array([.1,.1,.150]);goal=np.array([.1,.1,.165]);q=np.r_[xyz,0.,0.]
        path,reason,m=r.solve_remaining(Dummy(),q,xyz,goal,0,.06,500)
        self.assertIsNone(reason)
        self.assertEqual(m["steps"],120)
        np.testing.assert_array_equal(path[-1][:3],goal)
        self.assertLess(path[-1][2],.190)
        self.assertEqual(r.solve_remaining(Dummy(),q,xyz,goal,0,.06,194)[1],"time_budget")
        self.assertEqual(r.remaining_steps(goal,goal,.06)[1],"short_remainder")
        self.assertEqual(r.remaining_steps(xyz+[-.007,0,0],goal,.06)[1],"lateral_drift")

    def test_source_after_stop_and_delivery(self):
        d=r.v.Detector(("dev","box",37,39,6271000,145),"phase")
        d.keep[:]=True;d.noise[:]=0;d.gap[:]=0
        trace=[[1+10*i,"place",.01,.01,0.,64.,0.,0.,0.,0.,0.,False] for i in range(12)]
        p=r.g.recent(d,trace,61,31)
        self.assertFalse(r.g.eligible(p))
        p=r.g.recent(d,trace,71,31)
        self.assertEqual([x["source"] for x in p],[41,51])
        self.assertTrue(r.g.eligible(p))
        d.keep[5]=False
        self.assertFalse(r.g.eligible(r.g.recent(d,trace,71,31)))

    def test_permanent_stop_reasons(self):
        self.assertIsNone(r.stop_reason(.06,None,81,1))
        self.assertEqual(r.stop_reason(.06,None,82,1),"source_timeout")
        self.assertEqual(r.stop_reason(.053,None,30,None),"opening_drop")
        self.assertEqual(r.stop_reason(.06,{"force":[.13,0.]},30,None),"renewed_load")

    def test_archive(self):
        root=Path("experiments/withdrawal_timeout_recovery")
        if not (root/"holdout/summary.json").exists():self.skipTest("archive not collected")
        for split in ("dev","holdout"):
            self.assertEqual(r.summarize(r.load(root/split,split)),json.loads((root/split/"summary.json").read_bytes()))
if __name__=="__main__":unittest.main()
