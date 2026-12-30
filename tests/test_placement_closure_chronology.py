import unittest
import numpy as np
from robot_grasp.so101 import placement_closure_chronology as a


def pkt(t,p,opening,force=.1):
    return [t,p,force,force,0.,opening]


class PlacementClosureChronologyTests(unittest.TestCase):
    def test_carry_burst_fences(self):
        trace=[pkt(i,"carry",40) for i in range(11,111,10)]+[pkt(111,"place",31,3)]
        keep=np.ones(len(trace),bool);keep[2]=False
        early,s=a.carry_mask(trace,keep,110,"carry_early")
        late,t=a.carry_mask(trace,keep,110,"carry_late")
        self.assertEqual(s,[11,21,31,41,51]);self.assertEqual(t,[61,71,81,91,101])
        self.assertTrue(early[-1] and late[-1])
        self.assertFalse(late[2]);self.assertTrue(late[1])

    def test_missing_and_no_future(self):
        trace=[pkt(11,"lift",50),pkt(21,"lift",50),pkt(31,"carry",50),
               pkt(41,"carry",50),pkt(51,"place",49),pkt(61,"place",999),
               pkt(71,"place",46),pkt(81,"place",37,3),pkt(91,"place",-999,4)]
        keep=np.array([1,1,1,1,1,0,1,1,1],bool)
        noise=np.zeros((9,2));gap=np.zeros(9)
        p={"lift":21,"carry":41,"place":110}
        z=a.collect_packets(trace,keep,noise,gap,p,101)
        self.assertEqual(z["carry"]["ref_mm"],50)
        self.assertEqual(z["event"]["source"],81)
        r=a.chronology(50,z["place"],z["event"],110,20,3)
        self.assertEqual(r["category"],"earlier")
        self.assertEqual(r["first"]["usable"],92)
        self.assertEqual(r["prev"]["source"],51)
        self.assertEqual(r["observed_interval_ms"],40)
        self.assertEqual(r["vs_bilateral_ms"],20)
        self.assertEqual(r["vs_existing_ms"],18)
        self.assertFalse(r["unbounded_first"])
        self.assertEqual(a.chronology(50,z["place"],z["event"],110,20,10)["category"],"same")
        self.assertEqual(a.chronology(None,z["place"],z["event"],110,20,3)["category"],"missing_ref")
        self.assertEqual(a.chronology(50,[],None,110,None,3)["category"],"no_observation")

    def test_left_censor_and_no_bilateral(self):
        p={"source":51,"arrival":71,"usable":72,"opening_mm":40,"force_N":[.1,.1]}
        r=a.chronology(50,[p],None,100,None,3)
        self.assertEqual(r["category"],"no_bilateral_qualifies")
        self.assertTrue(r["unbounded_first"])
        self.assertIsNone(r["prev"]);self.assertIsNone(r["observed_interval_ms"])
        self.assertIsNone(r["vs_existing_ms"])
        self.assertEqual(a.chronology(50,[p],None,100,None,20)["category"],"no_bilateral_no_qualifying")

    def test_ref_before_place_and_negative_aperture(self):
        trace=[pkt(11,"carry",30),pkt(21,"carry",30),pkt(31,"place",-1,3)]
        z=a.collect_packets(trace,np.array([1,0,1],bool),np.zeros((3,2)),np.zeros(3),
                            {"lift":0,"carry":21,"place":51},51)
        self.assertIsNone(z["carry"]["ref_mm"])
        self.assertEqual(z["event"]["opening_mm"],-1)
        self.assertEqual(z["event"]["usable"],52)
        self.assertIsNone(a.collect_packets(trace,np.ones(3,bool),np.zeros((3,2)),np.zeros(3),
                            {"lift":0,"carry":21,"place":51},50)["event"])


if __name__=="__main__":
    unittest.main()
