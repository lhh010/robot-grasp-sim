import unittest
from pathlib import Path
import numpy as np
from robot_grasp.so101 import novel_height_factorial as n
from robot_grasp.so101 import novel_actions as a

class HeightFactorialTests(unittest.TestCase):
    def test_factorial_and_aliases(self):
        h=n.heights(dict(tcp_z_guess_m=.009))
        self.assertEqual(h["baseline"],(.012,.019))
        self.assertEqual(h["higher_pick"],(.013,.019))
        self.assertAlmostEqual(h["both"][1],.016)
        self.assertAlmostEqual(h["old_coupled13"][1],.020)
        self.assertEqual(len(set(n.heights(dict(tcp_z_guess_m=.014)).values())),2)

    def test_bottom_geometry(self):
        self.assertAlmostEqual(n.bottom_z(.020,np.eye(3),[.03,.015,.010]),.010)
        r=[[0,0,1],[0,1,0],[-1,0,0]]
        self.assertAlmostEqual(n.bottom_z(.020,r,[.03,.015,.010]),-.010)

    def test_splits(self):
        self.assertTrue(set(n.DIMS["dev"]).isdisjoint(n.DIMS["holdout"]))
        self.assertTrue(set(n.SEEDS["dev"]).isdisjoint(n.SEEDS["holdout"]))

    def test_stock_runtime_parity(self):
        rows=n.load(Path("experiments/so101_novel_transport/holdout"))
        obs=next(c["input"] for c in rows if c["input"]["identity"]=="holdout_0")
        item=n.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
        orig=a.ActionTrial(item)
        b=a.pack(orig,a.trial(orig,obs,3))
        e=n.FactorTrial(item)
        x=n.pack(e,n.trial(e,obs,n.heights(obs["candidate"])["baseline"]))
        for k in ("action","height_floor_m"):
            b["result"].pop(k)
        for k in ("planned_tcp_z_m","plan_prefix"):
            x["result"].pop(k)
        self.assertEqual(b["result"],x["result"])
        self.assertEqual(b["trace"],x["trace"])

    def test_loss_ordering(self):
        x=dict(audit=dict(boundary={"first_support":{"step":20},"loss_start":{"step":19}}))
        self.assertEqual(n.chronology(x),"loss_before_support")
        x["audit"]["boundary"]["loss_start"]["step"]=20
        self.assertEqual(n.chronology(x),"loss_at_support")
        x["audit"]["boundary"]["loss_start"]["step"]=21
        self.assertEqual(n.chronology(x),"loss_after_support")

if __name__=="__main__":
    unittest.main()
