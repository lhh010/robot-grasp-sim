import unittest
import numpy as np
from robot_grasp.so101 import carry_reference_audit as a


def packet(t,p,l,r,opening):
    return [t,p,l,r,0.,opening]


class CarryReferenceAuditTests(unittest.TestCase):
    def test_clock_drop_and_phase_fences(self):
        trace=[packet(11,"lift",1,1,50),packet(21,"lift",1,1,52),
               packet(31,"carry",1,1,51),packet(41,"carry",1,1,999),
               packet(51,"carry",1,1,49),packet(61,"carry",1,1,48),
               packet(71,"place",3,3,45),packet(81,"place",3,3,-999)]
        keep=np.array([1,1,1,0,1,1,1,1],bool)
        noise=np.zeros((8,2));gap=np.array([0,0,0,0,1,0,-.5,0])
        planned={"lift":21,"carry":61,"place":100}
        h=a.observe(trace,keep,noise,gap,planned,91)
        self.assertEqual(h["usable"],92)
        self.assertEqual(h["opening_mm"],44.5)
        self.assertEqual(h["references"]["lift100"]["ref_mm"],51)
        self.assertEqual(h["references"]["carry_late200"]["packets"],[[31,51.],[51,50.],[61,48.]])
        self.assertEqual(h["references"]["carry_late200"]["ref_mm"],50)
        self.assertEqual(h["drift_mm"]["carry_late200"],-1)
        self.assertEqual(h["references"]["carry_late200"]["latest_age_ms"],62)
        self.assertEqual(h["references"]["carry_late200"]["median_age_ms"],82)
        self.assertEqual(h["references"]["carry_late200"]["span_mm"],3)
        self.assertIsNone(a.observe(trace,keep,noise,gap,planned,90))
        self.assertEqual(h,a.observe(trace[:-1],keep,noise,gap,planned,91))

    def test_windows_distinct_and_missing(self):
        trace=[packet(91,"lift",1,1,50),packet(101,"lift",1,1,50),
               packet(111,"carry",1,1,50),packet(121,"carry",1,1,49),
               packet(251,"carry",1,1,46),packet(281,"carry",1,1,45),
               packet(291,"carry",1,1,44),packet(301,"carry",1,1,43),
               packet(311,"place",3,3,39)]
        keep=np.array([1,0,1,1,1,1,0,0,1],bool)
        p={"lift":101,"carry":301,"place":350}
        h=a.observe(trace,keep,np.zeros((9,2)),np.zeros(9),p,331)
        self.assertIsNone(h["references"]["lift100"]["relative_mm"])
        self.assertIsNone(h["references"]["carry_late100"]["relative_mm"])
        self.assertEqual(h["references"]["carry_early200"]["ref_mm"],49.5)
        self.assertEqual(h["references"]["carry_late200"]["ref_mm"],45.5)
        self.assertIsNone(h["drift_mm"]["carry_late200"])
        self.assertEqual(h["references"]["carry_late200"]["relative_mm"],-6.5)

    def test_same_case_rank_and_seed_resample(self):
        def row(seed,l,c):
            return {"args":["holdout","box",40,40,seed,145],"event":{"references":{
                "lift100":{"relative_mm":l},"carry_late200":{"relative_mm":c}}}}
        fail=[row(1,-4,-1),row(2,-8,-7),row(3,-9,None)]
        rel=[row(1,-3,-3),row(2,-6,-4)]
        x=a.paired(fail,rel,"carry_late200",[1,2,3])
        self.assertEqual(x["n"],[2,2])
        self.assertEqual(x["lift_auc"],.75)
        self.assertEqual(x["carry_auc"],.5)
        self.assertEqual(x["improved"],0)
        self.assertEqual(x["worsened"],1)
        self.assertEqual(x["tied"],3)
        self.assertLess(x["boot_defined"],2000)
        self.assertEqual(a.auc([1],[1]),.5)

    def test_reference_rejects_future_source(self):
        with self.assertRaises(ValueError):
            a.reference([(10,2.),(30,3.)],50,2.)
        self.assertIsNone(a.reference([(10,2.)],50,2.)["ref_mm"])


if __name__=="__main__":
    unittest.main()
