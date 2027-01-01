import unittest
from robot_grasp.so101 import moment_check as m


class TestMoment(unittest.TestCase):
    def test_gate(self):
        self.assertTrue(m.verify(True,1.6))
        self.assertFalse(m.verify(False,None))
        for error in (None,-1,1.61,float("nan")):
            self.assertIsNone(m.verify(True,error))

    def test_total_ambiguity(self):
        self.assertEqual(sum(m.PAIRS[0]),sum(m.PAIRS[1]))
        for pair in m.PAIRS[:2]:
            self.assertTrue(m.d.difference(28,sum(pair)))

    def test_physics(self):
        records = [m.simulate(("dev","box",36,44,9909000,t,"press",n)) for t,n in m.PAIRS[:2]]
        self.assertEqual([x["neighbor_g"] for x in records],[28,8])
        for x in records:
            self.assertEqual(len(x["prior"]),800)
            self.assertEqual(len(x["contacts"]),800)

    def test_jobs(self):
        self.assertEqual(len(set(m.jobs("dev"))),72)
        self.assertEqual(len(set(m.jobs("holdout"))),384)
        with self.assertRaises(ValueError):
            m.analyze([],"dev",[])
