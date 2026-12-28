import json
from pathlib import Path
import unittest

import numpy as np

from robot_grasp.so101 import guarded_withdrawal as g


class GuardedWithdrawalTests(unittest.TestCase):
    def test_packet_source_deadline_and_missing(self):
        d=g.v.Detector(("dev","box",36,38,6251000,145),g.RULE)
        d.keep[:]=True;d.noise[:]=0;d.gap[:]=0
        trace=[[10*i+1,"carry",0.,0.,0.,64.,0.,0.,0.,0.,0.,False] for i in range(10)]
        p=g.recent(d,trace,51,11)
        self.assertEqual([x["source"] for x in p],[21,31])
        self.assertTrue(g.eligible(p))
        d.keep[3]=False
        self.assertFalse(g.eligible(g.recent(d,trace,51,11)))
        self.assertTrue(all(x["arrival"]<=51 and x["source"]>11 for x in p))

    def test_ineligible_force_or_gap(self):
        a=dict(force=[.055,.04],gap_mm=60)
        self.assertTrue(g.eligible([a,a]))
        self.assertFalse(g.eligible([a,dict(force=[.056,0],gap_mm=60)]))
        self.assertFalse(g.eligible([a,dict(force=[0,0],gap_mm=57.99)]))

    def test_path_boundaries(self):
        class Dummy:
            lead=np.zeros(5);lo=np.full(5,-1.);hi=np.full(5,1.)
            def solve(self,xyz,yaw,start):
                q=np.array(start);q[1]=xyz[2];return q
        q=np.zeros(5);q[1]=.10
        p,reason,meta=g.solve_path(Dummy(),q,np.array([0.,0.,.10]),0)
        self.assertIsNone(reason)
        self.assertEqual(p.shape,(g.STEPS+1,5))
        np.testing.assert_array_equal(p[0],q)
        self.assertAlmostEqual(p[-1,1],.16)
        self.assertTrue(np.max(np.abs(np.diff(p,axis=0)/g.DT))<=1.5)
        self.assertEqual(g.solve_path(Dummy(),q,np.array([0.,0.,.18]),0)[1],"short_vertical")

    def test_archive(self):
        root=Path("experiments/guarded_withdrawal")
        if not (root/"holdout/summary.json").exists(): self.skipTest("archive not collected")
        for split in ("dev","holdout"):
            rows=g.load(root/split,split)
            self.assertEqual(g.summarize(rows),json.loads((root/split/"summary.json").read_bytes()))


if __name__=="__main__":
    unittest.main()
