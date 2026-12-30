import unittest
from robot_grasp.so101 import asymmetric_closure as a


def packet(t,force=(.1,.1),gap=10):
    return dict(source=t,usable=t+21,force_N=force,opening_mm=gap)


class AsymmetricTests(unittest.TestCase):
    def test_exact_history_limit(self):
        prior=[packet(1),packet(21)]
        self.assertEqual(a.detect(prior+[packet(101,(5,.1),7)],10)["both"],122)
        self.assertIsNone(a.detect(prior+[packet(111,(5,.1),7)],10)["both"])

    def test_intervening_packet(self):
        seq=[packet(1),packet(11),packet(21,(1,1)),packet(31,(.1,3),6)]
        hits=a.detect(seq,10)
        self.assertEqual(hits["asymmetric"],52)
        self.assertIsNone(hits["both"])
        self.assertIsNone(hits["history"])

    def test_current_load_and_closure_limits(self):
        for force in ((2,.1),(3,.25),(3,3)):
            hits=a.detect([packet(1),packet(11),packet(21,force,7)],10)
            self.assertIsNone(hits["both"])
            self.assertEqual(hits["history"],42)
        self.assertIsNone(a.detect([packet(1,gap=7)],None)["joint"])

    def test_existing_joint_is_retained(self):
        hits=a.detect([packet(1,gap=7)],10)
        self.assertTrue(all(t==22 for t in hits.values()))
