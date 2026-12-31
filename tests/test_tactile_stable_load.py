import unittest
from unittest.mock import patch
import numpy as np
from robot_grasp.so101 import tactile_stable_load as s


class StableLoadTests(unittest.TestCase):
    def setUp(self):
        self.record=dict(args=("dev","box",37,42,9191000,135,1.),gate="admitted",
            lower=1000,close=1400,lift=1975,complete=3000,abort=None,early_open=None,stop_step=None)
        self.ref=[dict(step=i,arrival=i+21,phase="lower",normal=[.01,.01],
                       tangent=[0.,0.],total=[0.,0.],acc=0.,vel=0.) for i in range(501,1001,10)]
        self.lift=[dict(step=i,arrival=i+21,phase="lift",normal=[1.,1.],
                       tangent=[.135*9.81/2]*2,total=[.135*9.81/2]*2,acc=0.,vel=.1)
                   for i in range(1401,1975,10)]
    def test_cohorts(self):
        dev,held=s.jobs("dev"),s.jobs("holdout")
        self.assertEqual((len(dev),len(held)),(48,240))
        self.assertFalse({x[1:4] for x in dev}&{x[1:4] for x in held})
        self.assertFalse({x[4] for x in dev}&{x[4] for x in held})
    def test_reference_age_distinguishes_stale(self):
        r=s.late_reference(self.ref,self.record,1900,1500)
        self.assertEqual(r["reason"],"age")
        r=s.late_reference(self.ref,self.record,1900,s.MAX_AGE_MS,s.MAX_MEDIAN_AGE_MS)
        self.assertTrue(r["valid"])
        self.assertEqual(r["last_age_ms"],1818)
    def test_late_age_limit(self):
        self.assertEqual(s.late_reference(self.ref,self.record,2200,s.MAX_AGE_MS,s.MAX_MEDIAN_AGE_MS)["reason"],"age")
    def test_clean_and_future_packet_invariance(self):
        with patch.object(s,"packets",return_value=self.ref+self.lift):
            r=s.evaluate_row(self.record,"delivered",1000)
        self.assertEqual(r["reasons"][s.PRIMARY],"scored")
        self.assertAlmostEqual(r["scores"][s.PRIMARY]["upper"],.135)
        self.assertEqual(r["remaining_ms"],150)
        self.assertLessEqual(r["latest_arrival"],1901)
        future=[dict(x,total=[100.,100.]) if x["arrival"]>1901 else x for x in self.lift]
        with patch.object(s,"packets",return_value=self.ref+future):
            self.assertEqual(r,s.evaluate_row(self.record,"delivered",1000))
    def test_missing_stable_blocks(self):
        unstable=[dict(x,acc=5.) for x in self.lift if x["step"]<1800]
        with patch.object(s,"packets",return_value=self.ref+unstable+self.lift[-14:-8]):
            self.assertEqual(s.evaluate_row(self.record,"stress",1000)["reasons"][s.PRIMARY],"stable_blocks")
    def test_no_stable_rows(self):
        with patch.object(s,"packets",return_value=self.ref+[dict(x,vel=.5) for x in self.lift]):
            self.assertEqual(s.evaluate_row(self.record,"stress",1000)["reasons"][s.PRIMARY],"no_stable")
    def test_contaminated_reference_abstains(self):
        contaminated=[dict(x,normal=[.3,.01]) for x in self.ref]
        with patch.object(s,"packets",return_value=contaminated+self.lift):
            self.assertEqual(s.evaluate_row(self.record,"stress",1000)["reasons"][s.PRIMARY],"reference_load")
    def test_cutoff(self):
        with patch.object(s,"packets",return_value=self.ref+self.lift):
            self.assertEqual(s.evaluate_row(dict(self.record,abort=1899),"delivered",1000)["reasons"][s.PRIMARY],"cutoff")
    def test_block_uncertainty(self):
        group1=[dict(self.lift[0],total=[.125*9.81/2]*2)]*3
        group2=[dict(self.lift[0],total=[.135*9.81/2]*2)]*3
        group3=[dict(self.lift[0],total=[.145*9.81/2]*2)]*3
        r=s.block_score([group1,group2,group3],dict(total_bias=[0,0],se_N=0))
        self.assertAlmostEqual(r["center"],.135)
        self.assertAlmostEqual(r["uncertainty"],.02/np.sqrt(3))
    def test_gate_requires_light_not_only_no_heavy(self):
        rows=[dict(args=x,gate="denied") for x in s.jobs("dev")]
        self.assertEqual(s.gate(s.summarize(rows)),[])


if __name__=="__main__":unittest.main()
