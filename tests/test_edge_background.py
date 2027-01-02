import json
import lzma
import unittest
from unittest.mock import patch

from robot_grasp.so101 import edge_background as a


class BackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(lzma.decompress(p.read_bytes()))
                    for p in sorted((a.ROOT/"dev").glob("*.xz"))]

    def test_gate(self):
        a.guard(a.ROOT)
        with patch.object(a,"manifest",return_value={}):
            with self.assertRaises(ValueError):
                a.guard(a.ROOT)

    def test_cohort(self):
        self.assertEqual(len(a.jobs("holdout")),240)
        self.assertTrue(set(a.SEEDS["dev"]).isdisjoint(a.SEEDS["holdout"]))
        self.assertTrue(set(a.ITEMS["dev"]).isdisjoint(a.ITEMS["holdout"]))
        with self.assertRaises(ValueError):
            a.analyze(self.rows[::-1],"dev")

    def test_pairs(self):
        with self.assertRaisesRegex(ValueError,"unpaired"):
            a.evaluate(dict(bare=self.rows[0]["bare"],full=self.rows[1]["full"]))

    def test_archive(self):
        self.assertEqual(a.analyze(self.rows,"dev"),json.loads((a.ROOT/"dev/summary.json").read_bytes()))

    def test_no_difference(self):
        r = self.rows[0]["full"]
        result = a.evaluate(dict(bare=r,full=r))
        self.assertEqual(result["restored"],0)
        self.assertEqual(result["masked"],result["full"]["top"])

    def test_no_missing_frame_injection(self):
        for row in self.rows:
            direct = a.edge.decide(row["full"]["frames"])
            self.assertEqual(a.evaluate(row)["full"],direct)
