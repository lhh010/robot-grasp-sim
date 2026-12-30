import unittest

import numpy as np

from robot_grasp.so101 import prelift_choice as p


class PreliftTests(unittest.TestCase):
    def test_future_and_missing_excluded(self):
        trace=[[i,"close",1,1,0,58] for i in (1,11,21,31,41,51,61,71)]
        keep=np.ones(8,bool)
        keep[4]=False
        noise=np.zeros((8,2))
        gap=np.zeros(8)
        values=p.received(trace,71,keep,noise,gap)
        self.assertEqual(len(values),2)
        trace[6][2]=99
        trace[4][2]=99
        self.assertEqual(values,p.received(trace,71,keep,noise,gap))

    def test_no_measurement_fallback(self):
        self.assertEqual(p.predict(None,None),("stock",None))

    def test_risk_guard(self):
        a=dict(success=.4,collision=.1,high=.2)
        b=dict(success=.9,collision=.1,high=.2)
        self.assertEqual(p.choose(dict(stock=a,early=b)),"early")
        for k in ("collision","high"):
            self.assertEqual(p.choose(dict(stock=a,early=dict(b,**{k:.3}))),"stock")
        self.assertEqual(p.choose(dict(stock=a,early=a)),"stock")

    def test_single_class_fit(self):
        x=np.zeros((10,3))
        for y in (np.zeros(10),np.ones(10)):
            w=p.fit(x,y)
            self.assertTrue(np.isfinite(w).all())
            self.assertAlmostEqual(p.logistic(w[0]),(sum(y)+.5)/11)

    def test_cohort(self):
        self.assertEqual(len(set(p.jobs())),128)
        self.assertFalse(set(p.SEEDS)&{x[4] for s in p.t.SIZES for x in p.t.jobs(s)})
