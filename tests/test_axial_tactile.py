import copy
import unittest

import numpy as np
from robot_grasp.so101 import axial_tactile as x


class AxialTactileTests(unittest.TestCase):
    def record(self):
        trace=[]
        for i in range(45):
            t=i*.02
            trace.append([1+10*i,"close" if i<20 else "lift",t,t+.002,
                          .9,.65,.66,.91,.67,.68,.3+.01*t,40.])
        return dict(args=["dev","box",38,41,9161000,135,1.],gate="admitted",
                    close=200,lift=500,complete=500,abort=None,early_open=None,
                    stop_step=None,trace=trace)

    def test_mirrored_static_support(self):
        for mass in x.MASSES:
            s=x.shell(mass)
            f=np.asarray(s["normal_tangent_total_N"])
            self.assertTrue(np.all(f[:,1]>0))
            self.assertAlmostEqual(f[:,2].sum(),s["weight_N"],places=5)

    def test_frame_and_geom_side(self):
        f=np.eye(3)
        np.testing.assert_allclose(x.contact_support(f,[3.,1.,2.],0,[0,0,1]),[3,2,2])
        np.testing.assert_allclose(x.contact_support(f,[3.,1.,2.],1,[0,0,1]),[3,-2,-2])

    def test_ideal_feature_and_apparent_mass(self):
        z=x.packets(self.record(),400,"ideal")
        self.assertEqual(len(z),16)
        self.assertAlmostEqual(z[0],40)
        self.assertAlmostEqual(z[6],1.32)
        self.assertAlmostEqual(z[8],1.34)
        self.assertAlmostEqual(z[10],.01)
        self.assertAlmostEqual(z[12],0)
        self.assertAlmostEqual(z[14],1.34/9.81)

    def test_label_independent_noise_and_suffix(self):
        r=self.record()
        b=copy.deepcopy(r)
        b["args"][5:]=[155,1.20]
        b["trace"]=b["trace"][:41]
        for s in x.STREAMS:
            self.assertEqual(x.packets(r,400,s),x.packets(b,400,s))

    def test_causal_cutoff_and_fail_closed(self):
        r=self.record()
        b=copy.deepcopy(r)
        for z in b["trace"]:
            if z[0]+21>401:
                z[5]+=100
        self.assertEqual(x.packets(r,400,"delivered"),x.packets(b,400,"delivered"))
        b["abort"]=400
        self.assertIsNone(x.packets(b,400,"delivered"))
        r["trace"]=r["trace"][:1]
        self.assertIsNone(x.packets(r,400,"delivered"))

    def test_disjoint_cohorts(self):
        for a,b in (("train","dev"),("train","holdout"),("dev","holdout")):
            self.assertFalse(set(x.SEEDS[a])&set(x.SEEDS[b]))
            self.assertFalse(set(x.OBJECTS[a])&set(x.OBJECTS[b]))
        self.assertEqual([len(x.jobs(s)) for s in x.SEEDS],[80,48,240])

    def test_zero_coverage_is_not_gate_pass(self):
        summary={"400":{s:{"total":{k:{"conservative":{"heavy_as_light":0,"light_coverage":0}}
                    for k in x.KINDS}} for s in ("delivered","stress")}}
        self.assertEqual(x.gate(summary),[])
        for s in summary["400"].values():
            s["total"]["tangent"]["conservative"]["light_coverage"]=1
        self.assertEqual(x.gate(summary),["tangent"])
        summary["400"]["stress"]["total"]["tangent"]["conservative"]["heavy_as_light"]=1
        self.assertEqual(x.gate(summary),[])
