import unittest
import numpy as np

from robot_grasp.so101 import descent_timing as a


class TimingTests(unittest.TestCase):
    def test_tail_keeps_original_waypoints(self):
        path=np.random.default_rng(1).normal(size=(576,6))
        tail=a.retime(path,"tail")
        self.assertEqual(len(tail)-len(path),288)
        np.testing.assert_array_equal(tail[:288],path[:288])
        np.testing.assert_array_equal(tail[287::2],path[287:])
        np.testing.assert_allclose(tail[288::2],.5*(path[287:-1]+path[288:]))

    def test_dwell_duration(self):
        path=np.arange(576.)[:,None]
        dwell=a.retime(path,"dwell")
        self.assertEqual(len(dwell),len(a.p.slow_path(path)))
        np.testing.assert_array_equal(dwell[:576],path)
        self.assertTrue(np.all(dwell[576:]==575))
        with self.assertRaises(ValueError):
            a.retime(path[1:],"tail")

    def test_no_crossing_cap(self):
        trace=[[1,"place",0,0,0,10],[11,"place",0,0,0,5]]
        channel=np.ones(2,bool),np.zeros((2,2)),np.zeros(2)
        plan=dict(carry=0,lift=0)
        packets,*_=a.p.delivered(trace,channel,plan,32)
        self.assertEqual([p["usable"] for p in packets],[22])

    def test_history_and_success_protection(self):
        r=a.history()
        self.assertEqual(r["counts"]["strict"]["closure"],0)
        hits=[x for x in r["cases"] if x["collision"]]
        self.assertEqual(sorted(x["lead_ms"]["closure"] for x in hits),[190,238])

    def test_independent(self):
        self.assertEqual(len(set(a.jobs("holdout"))),96)
        self.assertTrue(set(a.SEEDS["holdout"]).isdisjoint(a.p.SEEDS["holdout"]))
