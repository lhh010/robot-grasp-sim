import json
from pathlib import Path
import unittest

import numpy as np

from robot_grasp.so101 import burst_warning as b


class BurstTests(unittest.TestCase):
    def test_mask_only_removes_five(self):
        trace = [[i] for i in range(1,361,10)]
        keep = np.ones(len(trace),dtype=bool)
        keep[3] = False
        received = b.mask(trace,keep,360,160)
        self.assertEqual(list(np.where(keep!=received)[0]),[28,29,30,31,32])
        self.assertFalse(received[3])
        self.assertEqual(keep.sum(),35)

    def test_no_future_or_unilateral(self):
        trace = [[1,"carry",4,4],[11,"place",2,4],[21,"place",5,6]]
        noise = np.zeros((3,2))
        self.assertIsNone(b.bilateral(trace,[1]*3,noise,40))
        self.assertIsNone(b.bilateral(trace,[1,1,0],noise,41))
        self.assertEqual(b.bilateral(trace,[1]*3,noise,41),42)

    def test_one_vote_per_context(self):
        row = dict(group="failed")
        for t in b.BURSTS:
            row[str(t)] = {"gap1":60}
        self.assertFalse(b.adverse(row,"gap1",b.BURSTS))
        row["240"]["gap1"] = None
        self.assertTrue(b.adverse(row,"gap1",b.BURSTS))
        row["group"] = "released"
        self.assertTrue(b.adverse(row,"gap1",b.BURSTS))

    def test_archives(self):
        for split in b.SEEDS:
            root = Path("experiments/burst_warning")/split
            self.assertEqual(b.summarize(root,split),json.loads((root/"summary.json").read_bytes()))
