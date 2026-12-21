import unittest

import numpy as np

from robot_grasp.so101 import mug_loss_shadow as s


class LossShadowTests(unittest.TestCase):
    def test_two_observed_bilateral_then_two_both_low(self):
        high=s.packet((.02,.03),.035,"lift")
        low=s.packet((0.,0.),.035,"carry")
        stream=np.array([high]*20+[low]*50)
        self.assertEqual(s.alarms(0,stream,0,0,False),dict(load=30,gap=None,armed=10))
        self.assertEqual(s.alarms(0,stream,0,10,False)["load"],40)
        self.assertIsNone(s.alarms(0,stream[:31],0,10,False)["load"])
        self.assertIsNone(s.alarms(0,[low]*100,0,0,False)["load"])

    def test_missing_breaks_consecutive_low(self):
        high=s.packet((.03,.03),.034,"carry")
        low=s.packet((0.,0.),.034,"carry")
        stream=np.array([high]*40+[low]*30+[high]*30)
        self.assertEqual(s.alarms(0,stream,0,0,False)["load"],50)
        self.assertIsNone(s.alarms(0,stream,0,0,True)["load"])

    def test_gap_path_has_no_dependency_on_force_mask(self):
        masks=[(0.,0.),(.02,.02)]
        warns=[]
        for mask in masks:
            path=[s.packet(mask,.041-i*.00002,"carry") for i in range(101)]
            warns.append(s.alarms(0,path,0,0,False)["gap"])
        self.assertEqual(warns,[40,40])

    def test_shadow_observer_leaves_stock_execution_unchanged(self):
        a=s.Continuous("so101","mug")
        b=s.w.WindowContinuous("so101","mug")
        for e in (a,b):
            e.reset(5630111,True)
            e.evaluate(np.zeros(4))
        self.assertEqual(a.score,b.score)
        self.assertEqual(a.events,b.events)
        self.assertTrue(a.record()["stream"])


if __name__=="__main__":
    unittest.main()
