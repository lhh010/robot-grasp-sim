import unittest
from unittest.mock import patch
import numpy as np
from robot_grasp.so101 import common_bias as g


class CommonBiasTests(unittest.TestCase):
    def setUp(self):
        self.m=g.model()
        self.x=[135.,11.,136.,8.]
        self.w=dict(alarm=False,reason="valid")
    def test_frozen_model_monotonicity(self):
        self.assertAlmostEqual(g.d.score(self.m,self.x)-g.d.score(self.m,[134.,11.,135.,8.]),
            self.m["weight"][0]+self.m["weight"][2])
    def test_bound_covers_constant_offset_and_dispersion(self):
        upper=g.bound_score(self.m,self.x)
        for a in (0.,3.,6.):
            for b in (0.,6.):
                for u in (0.,3.,17.):
                    self.assertGreaterEqual(upper+1e-10,g.d.score(self.m,[135+a,u,136+b,0.]))
    def test_bound_is_stricter(self):
        self.assertGreater(g.bound_score(self.m,self.x),g.d.score(self.m,self.x))
    def test_invalid_features(self):
        with self.assertRaises(ValueError):g.bound_score(self.m,[1.,-1.,2.,3.])
        with self.assertRaises(ValueError):g.bound_score(self.m,[1.,0.,2.,float("nan")])
    def test_bias_uncertainty_abstains(self):
        z=dict(joint=dict(center=.142,upper=.150),pads=dict(center=.142,upper=.150),
               fusion=dict(upper=.150))
        result=g.decide(self.m,z,self.w)
        self.assertIs(result["learned"],True)
        self.assertIsNone(result["guard"])
        self.assertEqual(result["guard_reason"],"bias_uncertainty")
    def test_missing_pair(self):
        r=g.decide(self.m,dict(joint=None,pads=None,fusion=None),self.w)
        self.assertIsNone(r["guard"])
        self.assertEqual(r["guard_reason"],"invalid_pair")
    def test_post_reference_fault_only(self):
        jac=np.array([.3,.2,0.,0.,0.]);tau=np.ones(5);pads=np.array([.5,.5])
        samples={0:(1,"lower",tau,jac,0.,pads),1:(11,"lift",tau,jac,1.,pads)}
        with patch.object(g.f,"source",return_value=(samples,[True,True])):
            changed,keep=g.source({},"post6")
        self.assertIs(changed[0][2],tau)
        self.assertIs(changed[0][5],pads)
        diff=tau-changed[1][2]
        self.assertAlmostEqual(g.f.j.apparent(diff,jac)*9.81/(9.81+1.),.006)
        self.assertAlmostEqual(float(np.sum(pads-changed[1][5]))/(9.81+1.),.006)
        self.assertEqual(keep,[True,True])
    def test_reference_witness(self):
        jac=np.array([.3,.2,0.,0.,0.])
        data=[(i,"lower",np.zeros(5) if i<=750 else -.005*9.81*jac,jac,0.,
                np.zeros(2) if i<=750 else np.full(2,-.005*9.81/2))
              for i in range(501,1001,10)]
        z=g.reference_witness(data,dict(lower=1000))
        self.assertTrue(z["alarm"]);self.assertAlmostEqual(z["joint_delta_g"],-5.)
        self.assertAlmostEqual(z["pad_delta_g"],-5.)
        self.assertIsNone(g.reference_witness(data[:2],dict(lower=1000))["alarm"])
    def test_no_all_abstain_gate(self):
        v=dict(light=0,heavy_as_light=0,missing=48)
        self.assertFalse(g.gate(dict(n=48,physics=dict(strict=48),
                               totals={s:{g.PRIMARY:v} for s in g.STREAMS})))
    def test_cohorts(self):
        dev,held=g.jobs("dev"),g.jobs("holdout")
        self.assertEqual((len(dev),len(held)),(48,240))
        self.assertFalse({x[1:4] for x in dev}&{x[1:4] for x in held})
        self.assertFalse({x[4] for x in dev}&{x[4] for x in held})


if __name__=="__main__":unittest.main()
