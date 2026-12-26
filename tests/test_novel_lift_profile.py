import unittest
from pathlib import Path
import numpy as np
from robot_grasp.so101 import novel_lift_profile as p

class LiftProfileTests(unittest.TestCase):
    def test_curve_endpoints_and_monotonic(self):
        t=np.linspace(0,1,576)
        for m in p.MODES:
            y=p.curve(t,m)
            self.assertEqual(y[0],0)
            self.assertEqual(y[-1],1)
            self.assertTrue(np.all(np.diff(y)>=0))
        self.assertLess(p.curve(t,"quintic")[1],p.curve(t,"blend")[1])
        self.assertLess(p.curve(t,"blend")[1],p.curve(t,"baseline")[1])

    def test_split_disjoint(self):
        self.assertFalse(set(p.DIMS["dev"])&set(p.DIMS["holdout"]))
        self.assertFalse(set(p.SEEDS["dev"])&set(p.SEEDS["holdout"]))

    def test_no_lift_categories(self):
        x=dict(audit=dict(acquired=[1],off_support=[2],pre_scored_loss=[3]),result=dict(lift=False))
        self.assertEqual(p.no_lift(x),"below_threshold_loss")
        x["audit"]["off_support"]=None
        self.assertEqual(p.no_lift(x),"off_support_unconfirmed")
        x["audit"]["acquired"]=None
        self.assertEqual(p.no_lift(x),"acquisition_unconfirmed")
        x["result"]["lift"]=True
        self.assertEqual(p.no_lift(x),"scored_lift")

    def test_stock_and_nonlift_parity(self):
        obs=p.h.load(Path("experiments/so101_novel_timing/dev"))[0]["input"]
        item=p.h.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
        pair=p.h.heights(obs["candidate"])["baseline"]
        old=p.h.FactorTrial(item)
        e=p.ProfileTrial(item)
        b=p.h.trial(old,obs,pair)
        n=p.h.trial(e,obs,pair)
        self.assertEqual(b,n)
        self.assertEqual(old.trace,e.trace)
        prefix=e.audit["pre_lift_prefix"]
        phases=e.audit["paths"]
        for m in p.MODES[1:]:
            e.mode=m
            p.h.trial(e,obs,pair)
            self.assertEqual(prefix,e.audit["pre_lift_prefix"])
            for stage in p.STAGES:
                if stage!="lift":
                    self.assertEqual(phases[stage],e.audit["paths"][stage])
            self.assertNotEqual(phases["lift"]["sha256"],e.audit["paths"]["lift"]["sha256"])
            self.assertEqual(e.audit["paths"]["lift"]["steps"],phases["lift"]["steps"])

if __name__=="__main__":
    unittest.main()
