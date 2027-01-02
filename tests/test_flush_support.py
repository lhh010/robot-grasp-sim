import json
import lzma
import unittest

from robot_grasp.so101 import flush_support as a


class FlushTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(lzma.decompress(p.read_bytes()))
                    for p in sorted((a.ROOT/"dev").glob("*.xz"))]

    def test_replay(self):
        self.assertEqual(a.analyze(self.rows,"dev"),json.loads((a.ROOT/"dev/summary.json").read_bytes()))
        with self.assertRaisesRegex(ValueError,"gate failed"):
            a.guard(a.ROOT)

    def test_cohort(self):
        self.assertEqual(len(a.jobs("holdout")),900)
        self.assertFalse(set(a.SEEDS["dev"]) & set(a.SEEDS["holdout"]))
        self.assertFalse(set(a.ITEMS["dev"]) & set(a.ITEMS["holdout"]))
        with self.assertRaises(ValueError):
            a.analyze(self.rows[::-1],"dev")

    def test_pairing(self):
        bad = dict(self.rows[0],xyz=[1.,2.,3.])
        with self.assertRaisesRegex(ValueError,"unmatched"):
            a.analyze([bad,*self.rows[1:]],"dev")

    def test_both_sides(self):
        for r in self.rows[:15]:
            d = a.decide(r["frames"])
            self.assertEqual(d["both"]["admit"],d["front"]["admit"] and d["back"]["admit"])
            self.assertLessEqual(d["active"]["frames"],2)
            self.assertEqual(a.difference(r["frames"]["top"],r["frames"]["top"]),0)
