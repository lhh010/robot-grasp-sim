import gzip
import json
from pathlib import Path
import unittest
import numpy as np
from robot_grasp.so101 import novel_lift_exit as e


class CombinedTests(unittest.TestCase):
    def historical_values(self):
        path=Path("experiments/so101_novel_lift_exit/historical/historical.json.gz")
        return json.loads(gzip.decompress(path.read_bytes()))["values"]

    def test_historical_exit_cannot_score_success(self):
        data=self.historical_values()
        shadow,active=data["quintic_shadow"],data["quintic_both"]
        e.pair_check(shadow,active,"nominal")
        self.assertTrue(active["exit"]["aborted"])
        active["result"]["success"]=True
        with self.assertRaisesRegex(ValueError,"exit score"):
            e.pair_check(shadow,active,"nominal")

    def test_historical_exit_must_follow_trigger(self):
        data=self.historical_values()
        shadow,active=data["quintic_shadow"],data["quintic_both"]
        active["exit"]["aborted"]=False
        with self.assertRaisesRegex(ValueError,"trigger"):
            e.pair_check(shadow,active,"nominal")

    def test_quintic_frozen(self):
        t=np.linspace(0,1,576)
        q=e.quintic(t)
        self.assertEqual((q[0],q[-1]),(0,1))
        self.assertTrue(np.all(np.diff(q)>=0))
        self.assertAlmostEqual(q[0]+q[-1],1)
        self.assertLess(q[1],t[1]*t[1]*(3-2*t[1]))
        self.assertEqual(e.quintic(.5),.5)

    def test_matrix_and_split(self):
        self.assertEqual(len(e.MODES),6)
        self.assertEqual(len(set(e.MODES)),6)
        self.assertFalse(set(e.DIMS["dev"])&set(e.DIMS["holdout"]))
        self.assertFalse(set(e.SEEDS["dev"])&set(e.SEEDS["holdout"]))
        self.assertEqual(len(e.SEEDS["holdout"])*len(e.DIMS["holdout"]),60)
        self.assertEqual(e.ex.ACTION,3)
        self.assertEqual(e.ex.a.ACTIONS[e.ex.ACTION],(.012,.46))

    def test_rejected_pair_cannot_succeed(self):
        x=dict(result=dict(initial_hash="hash",status="reject",success=False),audit=None)
        e.pair_check(x,x,"nominal")
        with self.assertRaises(AssertionError):
            e.pair_check(x,dict(x,result=dict(x["result"],success=True)),"nominal")


if __name__=="__main__":
    unittest.main()
