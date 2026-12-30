import unittest
from unittest.mock import patch

from robot_grasp.so101 import seed_consensus as s


class ConsensusTests(unittest.TestCase):
    def test_unanimity(self):
        with patch.object(s.p,"predict",side_effect=lambda x,m:(m,None)):
            for base,variants,expected in [
                    ("early",["early"]*14,"early"),
                    ("stock",["early"]*14,"stock"),
                    ("early",["early"]*13+["stock"],"stock")]:
                self.assertEqual(s.choice([],base,variants)["consensus"],expected)

    def test_no_packets(self):
        self.assertEqual(s.choice(None,"early",[{}]*14)["consensus"],"stock")
        with self.assertRaises(ValueError):
            s.choice(None,"early",[])

    def test_seeds(self):
        self.assertEqual(len(set(s.jobs())),96)
        test={x[4] for x in s.jobs()}
        self.assertFalse(test & {x[4] for x in s.a.jobs()})
        for split in s.p.t.SIZES:
            self.assertFalse(test & {x[4] for x in s.p.t.jobs(split)})
