import unittest

import numpy as np

from robot_grasp.so101 import selector_delay as s


class DelayTests(unittest.TestCase):
    def test_scheduled_drop_is_not_received_drop(self):
        trace=[[t,"close",0.,0.,0.,float(t)] for t in range(1,81,10)]
        keep=np.ones(8,dtype=bool)
        keep[5]=False
        channel=(keep,np.zeros((8,2)),np.zeros(8))
        def gaps(delay,drop):
            return [x[2] for x in s.delivered(trace,75,channel,delay,drop)]
        self.assertEqual(gaps(40,1),[31,41])
        self.assertEqual(gaps(60,0),[31,41])
        self.assertEqual(gaps(40,2),[31])
        self.assertEqual(gaps(100,0),[])
        self.assertEqual(sum(keep),7)

    def test_union_does_not_multiply_cases(self):
        row=dict(args=[0],stock=dict(success=True,high=False,collision=False,alarm=False),
                 early=dict(success=False,high=True,collision=True,alarm=False),
                 lanes={k:dict(mode="early" if k in ("d60","drop1") else "stock",packets=2)
                        for k in s.LANES})
        d=s.aggregate([row])
        for cases in d["union"].values():
            self.assertEqual(len(cases),1)
            self.assertEqual(cases[0]["lanes"],["d60","drop1"])

    def test_bad_delays(self):
        with self.assertRaises(ValueError):
            s.delivered([],0,None,39,0)
