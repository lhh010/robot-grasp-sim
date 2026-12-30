import copy
import unittest
import numpy as np
from robot_grasp.so101 import tactile_zero as x


class TactileZeroTests(unittest.TestCase):
    def record(self):
        raw=[]
        for j in range(150):
            step=j*10+1
            phase="approach" if step<=400 else ("close" if step<=1000 else "lift")
            t=(step-1)*.002
            n=0. if phase=="approach" else .9
            z=0. if phase=="approach" else .66
            raw.append([step,phase,t,t+.002,n,z,z,n,z,z,.1+.01*t,40.])
        return dict(args=["dev","box",37,39,9171000,135,1.],gate="admitted",
                    close=1000,lift=1600,complete=1600,abort=None,early_open=None,stop_step=None,trace=raw)

    def test_sign(self):
        np.testing.assert_allclose(x.contact_support(np.eye(3),[3.,1.,2.],0,[0,0,1]),[3,2,2])
        np.testing.assert_allclose(x.contact_support(np.eye(3),[3.,1.,2.],1,[0,0,1]),[3,-2,-2])

    def test_reference_only_predeclared_early(self):
        r=self.record()
        p=x.observe_packets(r,"delivered")
        ref=x.reference(p)
        self.assertTrue(ref["valid"])
        self.assertLessEqual(ref["last_source"],x.CAL_END)
        b=copy.deepcopy(p)
        for v in b:
            if v["step"]>x.CAL_END:
                v["total"]=[1000,1000];v["normal"]=[1000,1000]
        self.assertEqual(ref,x.reference(b))

    def test_dirty_and_missing_fail_closed(self):
        rec=self.record()
        z=x.row_features(rec,"contaminated",400)
        self.assertFalse(z["reference"]["valid"])
        self.assertIsNone(z["zeroed"]);self.assertIsNotNone(z["raw"])
        p=x.observe_packets(rec,"delivered")
        self.assertEqual(x.reference(p[-3:])["reason"],"missing")
        p2=copy.deepcopy(p)
        early=next(v for v in p2 if v["step"]<=x.CAL_END)
        early["normal"]=[.4,0.]
        self.assertEqual(x.reference(p2)["reason"],"load")

    def test_label_independent_noise_and_suffix(self):
        a=self.record();b=copy.deepcopy(a)
        b["args"][5:]=[155,1.20]
        b["trace"]=b["trace"][:125]
        for stream in x.STREAMS:
            self.assertEqual(x.row_features(a,stream,400),x.row_features(b,stream,400))

    def test_causal_deadline(self):
        r=self.record();b=copy.deepcopy(r)
        for v in b["trace"]:
            if v[0]+21>1201:v[5]+=100
        self.assertEqual(x.row_features(r,"delivered",400),x.row_features(b,"delivered",400))
        b["abort"]=1200
        self.assertIsNone(x.row_features(b,"delivered",400)["raw"])

    def test_bias_removal_exact_constructed_sample(self):
        p=[]
        for step in range(1,200,10):
            p.append(dict(step=step,arrival=step+21,phase="approach",normal=[.02,.02],
                          tangent=[.05,-.02],total=[.05,-.02],opening=40.,vel=0.,acc=0.))
        for step in range(1001,1200,10):
            p.append(dict(step=step,arrival=step+21,phase="lift",normal=[.9,.9],
                          tangent=[.71,.64],total=[.71,.64],opening=35.,vel=0.,acc=0.))
        z=x.features(p,self.record(),400)
        self.assertTrue(z["reference"]["valid"])
        self.assertAlmostEqual(z["raw"][14],1.35/9.81)
        self.assertAlmostEqual(z["zeroed"][14],1.32/9.81)
        self.assertAlmostEqual(z["zeroed_upper"],1.32/9.81)

    def test_disjoint(self):
        self.assertEqual([len(x.jobs(s)) for s in x.SEEDS],[80,48,240])
        for a,b in (("train","dev"),("dev","holdout"),("train","holdout")):
            self.assertFalse(set(x.SEEDS[a])&set(x.SEEDS[b]))
            self.assertFalse(set(x.OBJECTS[a])&set(x.OBJECTS[b]))

    def test_primary_gate(self):
        raw=dict(light=24,light_coverage=18,heavy_as_light=2)
        good=dict(light=24,light_coverage=20,heavy_as_light=0)
        table={s:{"total":{"raw_upper":raw.copy(),"zeroed_upper":good.copy()},"reference_reasons":{}}
               for s in x.STREAMS}
        d={"400":table}
        self.assertTrue(x.gate(d))
        d["400"]["stress"]["total"]["zeroed_upper"]["heavy_as_light"]=1
        self.assertFalse(x.gate(d))
        d["400"]["stress"]["total"]["zeroed_upper"]["heavy_as_light"]=0
        d["400"]["contaminated"]["reference_reasons"]["valid"]=1
        self.assertFalse(x.gate(d))
