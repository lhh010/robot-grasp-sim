import copy
import unittest
import numpy as np
from robot_grasp.so101 import tactile_late_zero as x


class LateZeroTests(unittest.TestCase):
    def record(self):
        trace=[]
        for j in range(200):
            k=1+10*j
            t=(k-1)*.002
            phase="approach" if k<=800 else ("lower" if k<=1325 else ("close" if k<=1730 else "lift"))
            n=0. if phase in ("approach","lower") else .9
            z=0. if n==0 else .67
            trace.append([k,phase,t,t+.002,n,z,z,n,z,z,.1+.01*t,40.])
        return dict(args=["dev","box",36,40,9181000,135,1.],gate="admitted",
                    lower=1325,close=1730,lift=2305,complete=2305,abort=None,early_open=None,stop_step=None,trace=trace)

    def test_sign(self):
        np.testing.assert_allclose(x.contact_support(np.eye(3),[3.,1.,2.],0,[0,0,1]),[3,2,2])
        np.testing.assert_allclose(x.contact_support(np.eye(3),[3.,1.,2.],1,[0,0,1]),[3,-2,-2])

    def test_dirty_late_and_blackout_fail_closed(self):
        for s in ("late_contamination","late_missing"):
            z=x.evaluate_row(self.record(),s,400)
            self.assertFalse(z["reference"]["late"]["valid"])
            self.assertIsNone(z["scores"]["late"])
            self.assertIsNone(z["scores"]["drift"])
            self.assertIsNotNone(z["scores"]["raw"])

    def test_reference_uses_no_future(self):
        r=self.record();p=x.packets(r,"delivered")
        a=x.references(p,r,1930)
        b=copy.deepcopy(p)
        for v in b:
            if v["step"]>r["lower"]:
                v["total"]=[1000,1000];v["normal"]=[1000,1000]
        self.assertEqual(a,x.references(b,r,1930))
        self.assertTrue(a["late"]["valid"])
        self.assertLess(a["late"]["last_age_ms"],a["early"]["last_age_ms"])
        self.assertFalse(x.references(p,r,2200)["late"]["valid"])

    def test_label_independent_noise_and_suffix(self):
        r=self.record();b=copy.deepcopy(r)
        b["args"][5:]=[155,1.20];b["trace"]=b["trace"][:194]
        for s in x.STREAMS:
            a=x.evaluate_row(r,s,400);c=x.evaluate_row(b,s,400)
            self.assertEqual({k:v for k,v in a.items() if k!="args"},{k:v for k,v in c.items() if k!="args"})

    def test_causal_cutoff_and_stop(self):
        r=self.record();b=copy.deepcopy(r)
        for v in b["trace"]:
            if v[0]+21>1931:v[5]+=1000
        self.assertEqual(x.evaluate_row(r,"delivered",400),x.evaluate_row(b,"delivered",400))
        b["abort"]=1930
        self.assertIsNone(x.evaluate_row(b,"delivered",400)["scores"]["raw"])

    def test_constructed_bias_and_bounded_drift(self):
        ref=dict(valid=True,total_bias=[.05,.04],middle=1000.,se_N=.0)
        old=dict(valid=True,total_bias=[.01,.02],middle=200.,se_N=.0)
        r=[dict(step=1800,acc=0.,total=[.75,.72])]*3
        raw=x.score(r);late=x.score(r,ref);drift=x.score(r,ref,old)
        self.assertAlmostEqual(raw["median"],1.47/9.81)
        self.assertAlmostEqual(late["median"],1.38/9.81)
        self.assertAlmostEqual(drift["median"],1.32/9.81)
        np.testing.assert_allclose(drift["slope_N_s"],[.025,.0125],rtol=0,atol=1e-15)
        old["total_bias"]=[-10.,10.]
        self.assertEqual(x.score(r,ref,old)["slope_N_s"],[.03,-.03])

    def test_disjoint(self):
        self.assertEqual([len(x.jobs(s)) for s in x.SEEDS],[48,240])
        self.assertFalse(set(x.SEEDS["dev"])&set(x.SEEDS["holdout"]))
        self.assertFalse(set(x.OBJECTS["dev"])&set(x.OBJECTS["holdout"]))

    def test_gate(self):
        raw=dict(light=24,light_coverage=10,heavy_as_light=0,n=48,missing=0)
        high=dict(light=24,light_coverage=20,heavy_as_light=0,n=48,missing=0)
        blocked=dict(light=24,light_coverage=0,heavy_as_light=0,n=48,missing=48)
        t={s:{"total":{k:{"upper":(raw if k=="raw" else (blocked if s in ("late_contamination","late_missing") else high)).copy()}
                 for k in x.RULES},"reference_reasons":{"late":{}}} for s in x.STREAMS}
        self.assertEqual(x.gate({"400":t}),["late","drift"])
        t["stress"]["total"]["late"]["upper"]["heavy_as_light"]=1
        self.assertEqual(x.gate({"400":t}),["drift"])
        t["late_missing"]["reference_reasons"]["late"]["valid"]=1
        self.assertEqual(x.gate({"400":t}),[])
