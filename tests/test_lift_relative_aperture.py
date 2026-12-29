import unittest
import numpy as np
from robot_grasp.so101 import lift_relative_aperture as a


def packet(src,phase,f1,f2,opening):
    return [src,phase,f1,f2,0.,opening]


class LiftRelativeApertureTests(unittest.TestCase):
    def test_delivered_reference_and_elapsed_time(self):
        trace=[packet(11,"lift",1,1,40),packet(21,"lift",1,1,400),
               packet(31,"lift",1,1,42),packet(41,"carry",1,1,43),
               packet(51,"place",.1,.1,40),packet(61,"place",.1,.1,999),
               packet(71,"place",3,4,32),packet(81,"place",3,4,-999)]
        keep=np.array([1,0,1,1,1,0,1,1],dtype=bool)
        noise=np.zeros((8,2)); gap=np.array([1,0,-1,0,.5,0,-.5,0])
        hit=a.observe(trace,keep,noise,gap,31,91)
        self.assertEqual(hit["reference_packets"],[[11,41.],[31,41.]])
        self.assertEqual(hit["relative_mm"],-9.5)
        self.assertEqual(hit["source"],71)
        self.assertEqual(hit["arrival"],91)
        self.assertEqual(hit["usable"],92)
        self.assertEqual(hit["delta_time_ms"],40)
        self.assertEqual(hit["rate_mm_s"],-225.)
        self.assertEqual(hit["reference_age_ms"],122)
        self.assertFalse(hit["previous_scheduled_low"])
        self.assertIsNone(a.observe(trace,keep,noise,gap,31,90))
        changed=trace[:-1]+[packet(81,"place",0,0,99999)]
        self.assertEqual(hit,a.observe(changed,keep,noise,gap,31,91))

    def test_reference_missing_and_low_predecessor(self):
        trace=[packet(1,"lift",1,1,50),packet(11,"place",.1,.1,50),
               packet(21,"place",3,3,49)]
        hit=a.observe(trace,np.ones(3,dtype=bool),np.zeros((3,2)),np.zeros(3),1,41)
        self.assertIsNone(hit["relative_mm"])
        self.assertIsNone(hit["relative_fraction"])
        self.assertIsNone(hit["reference_age_ms"])
        self.assertTrue(hit["previous_scheduled_low"])
        self.assertEqual(hit["delta_mm"],-1)

    def test_first_packet_has_no_rate_and_negative_opening_preserved(self):
        trace=[packet(1,"lift",1,1,0),packet(11,"lift",1,1,.5),
               packet(21,"place",3,3,-.2)]
        hit=a.observe(trace,np.ones(3,dtype=bool),np.zeros((3,2)),np.zeros(3),11,41)
        self.assertEqual(hit["opening_mm"],-.2)
        self.assertIsNone(hit["rate_mm_s"])
        self.assertIsNone(hit["relative_fraction"])
        self.assertAlmostEqual(hit["relative_mm"],-.45)

    def test_auc_orientation_and_ties(self):
        self.assertEqual(a.auc([-1,0],[0,1]),.875)
        self.assertIsNone(a.auc([], [1]))


if __name__=="__main__":
    unittest.main()
