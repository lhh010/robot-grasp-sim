import json
from pathlib import Path
import unittest

from robot_grasp.so101 import bounded_gap as b

ROOT = Path("experiments/bounded_gap")


class GapTests(unittest.TestCase):
    def test_single_missing_and_delivery(self):
        trace = [[s,"place",3.,0.] for s in (1,11,21)]
        def result(end,budget):
            return b.detect(trace,[True,False,True],[[0,0]]*3,end,budget)
        self.assertIsNone(result(41,0))
        self.assertIsNone(result(40,1))
        self.assertEqual(result(41,1),dict(first=1,last=21,usable=42,age_ms=82))
        trace[1][2] = 900
        self.assertEqual(result(41,1)["age_ms"],82)

    def test_reset_and_expiry(self):
        trace = [[s,"place",3.,0.] for s in (1,11,21,31)]
        def detect(keep,budget=2):
            return b.detect(trace,keep,[[0,0]]*4,100,budget)
        self.assertIsNone(detect([1,0,0,1],1))
        self.assertEqual(detect([1,0,0,1])["age_ms"],102)
        trace[1][2] = 2.
        self.assertIsNone(detect([1,1,0,1]))
        trace[1][1] = "release"
        self.assertIsNone(detect([1,0,0,1]))
        self.assertIsNone(detect([0,0,0,1]))

    def test_future_changes_ignored(self):
        trace = [[s,"place",3.,0.] for s in (1,11,21)]
        x = b.detect(trace,[1]*3,[[0,0]]*3,100,1)
        trace[2][2] = 1.
        self.assertEqual(x,b.detect(trace,[1]*3,[[0,0]]*3,100,1))

    def test_archives(self):
        for split in ("history","dev","holdout"):
            source = b.d.ROOT/"holdout" if split=="history" else ROOT/split
            expected = json.loads((ROOT/split/"summary.json").read_bytes())
            self.assertEqual(b.summarize(source,split),expected)
            if split=="history":
                self.assertEqual(expected["groups"]["failed"]["gap1"]["short"],1)

    def test_disjoint(self):
        self.assertEqual(len(set(b.jobs("holdout"))),240)
        self.assertTrue(set(b.SEEDS["holdout"]).isdisjoint(b.SEEDS["dev"]))
        self.assertTrue(set(b.SEEDS["holdout"]).isdisjoint(b.d.SEEDS["holdout"]))
