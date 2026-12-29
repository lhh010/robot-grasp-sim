import unittest
import numpy as np
from robot_grasp.so101.pending_impact import pending


class PendingTests(unittest.TestCase):
    def hit(self, keep, end=51):
        trace = [[1,"place",0,0],[11,"place",4,4],[21,"place",4,0],[31,"place",1,1]]
        return pending(trace,keep,np.zeros((4,2)),end)

    def test_timeout_and_cutoff(self):
        self.assertEqual(self.hit([1,1,0,0]),52)
        self.assertIsNone(self.hit([1,1,0,0],50))

    def test_arrival_priority(self):
        self.assertIsNone(self.hit([1,1,0,1]))
        self.assertEqual(self.hit([1,1,1,1]),42)
        self.assertEqual(self.hit([0,1,1,1]),32)
