import copy
import gzip
import json
from pathlib import Path
import unittest

from robot_grasp.so101 import lift_stop as m


class StopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads(gzip.decompress(Path("experiments/lift_stop/dev/runs.json.gz").read_bytes()))

    def test_two_fingers_full_window(self):
        tail = [[0.,.01]]*50
        self.assertTrue(m.empty(tail))
        self.assertFalse(m.empty(tail[:-1]))
        for bad in ([0.,.011],[.011,0.],[float("nan"),0.],[-1.,0.]):
            self.assertFalse(m.empty([bad]+tail[1:]))

    def test_late_stop_counts_collision(self):
        for row in self.rows:
            v = m.verify(row)
            self.assertEqual(v["stop"],row["args"][-1]==210)
            if v["stop"]:
                self.assertTrue(v["unsafe_exit"])
                self.assertEqual(v["saved_ms"],2650)
                self.assertFalse(v["guard_success"])
            else:
                self.assertTrue(v["guard_success"])

    def test_counterfactual(self):
        for bad in ("trajectory","boundary","mass","contacts_bad"):
            row = copy.deepcopy(self.rows[0])
            row["runs"][1][bad] = "changed"
            with self.assertRaises(ValueError):
                m.verify(row)

    def test_archives(self):
        for split in m.SIZES:
            root = Path("experiments/lift_stop")/split
            rows = json.loads(gzip.decompress((root/"runs.json.gz").read_bytes()))
            self.assertEqual(m.summarize(rows,split),json.loads((root/"summary.json").read_bytes()))
            with self.assertRaises(ValueError):
                m.summarize(rows[:-1],split)

    def test_physical_pair(self):
        r = m.simulate("box",34,32,6201000,210)
        self.assertTrue(m.verify(r)["stop"])
