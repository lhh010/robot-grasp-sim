import unittest
import numpy as np
from robot_grasp.so101 import arrival_window as a


class ArrivalTests(unittest.TestCase):
    def test_time_bounds(self):
        trace=[[t,"close",1.,1.,0.,t] for t in range(1,111,10)]
        keep=np.ones(len(trace),bool)
        channel=keep,np.zeros((len(trace),2)),np.zeros(len(trace))
        self.assertEqual([v[2] for v in a.arrivals(trace,101,channel,100)],[11,21,31,41,51])
        self.assertEqual(a.s.delivered(trace,101,channel,100,0),[])
        keep[5]=False
        trace[3][1]="lower"
        self.assertEqual([v[2] for v in a.arrivals(trace,101,channel,100)],[11,21,41])

    def test_independent(self):
        self.assertEqual(len(set(a.jobs())),96)
        self.assertFalse(set(x[4] for x in a.jobs()) & set(a.p.SEEDS))

    def test_no_future(self):
        trace=[[1,"close",1,1,0,30],[11,"close",99,99,0,0]]
        channel=np.ones(2,bool),np.zeros((2,2)),np.zeros(2)
        self.assertEqual(a.arrivals(trace,21,channel,40),[[1,0,30]])
