import unittest
import numpy as np

from robot_grasp.so101 import eccentric_load as e


class TestEccentric(unittest.TestCase):
    def test_body_frame(self):
        for dx in e.OFFSETS:
            m,_ = e.eccentric_bench(e.jobs("dev")[0][:7],dx)
            data = e.mj.MjData(m)
            e.mj.mj_forward(m,data)
            body = m.geom_bodyid[m.geom("target").id]
            np.testing.assert_allclose(e.displacement(m,data,body),[dx,0,0],atol=1e-8)

    def test_pairs(self):
        self.assertEqual(len(set(e.jobs("dev"))),72)
        jobs = e.jobs("holdout")
        self.assertEqual(len(set(jobs)),384)
        for i in range(0,len(jobs),3):
            self.assertEqual(len(set(x[:-1] for x in jobs[i:i+3])),1)
            self.assertEqual(tuple(x[-1] for x in jobs[i:i+3]),e.OFFSETS)

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            e.analyze([], "dev",[])
