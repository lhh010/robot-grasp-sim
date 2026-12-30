import unittest
from collections import Counter

from robot_grasp.so101 import common_placement as c


class CommonTests(unittest.TestCase):
    def test_design(self):
        rows=c.jobs("holdout")
        self.assertEqual(len(set(rows)),96)
        self.assertEqual(set(Counter(r[4] for r in rows).values()),{8})
        self.assertEqual(len(set(r[4] for r in rows)),12)
        self.assertTrue(set(c.SEEDS["dev"]).isdisjoint(c.SEEDS["holdout"]))
        self.assertEqual(len(c.history()),5)

    def test_missing_lane(self):
        args=c.jobs("dev")[0]
        with self.assertRaisesRegex(ValueError,"missing lane"):
            c.case(dict(results={"stock":{}}),args)

    def test_no_unpaired_deletion(self):
        rows=c.jobs("dev")
        with self.assertRaises(ValueError):
            c.analyze([],rows)

    def test_modes(self):
        self.assertEqual(len(c.MODES),8)
        for left,right in c.CONTRASTS:
            self.assertIn(left,c.MODES)
            self.assertIn(right,c.MODES)
