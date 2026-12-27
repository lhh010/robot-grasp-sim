import copy
import gzip
import json
from pathlib import Path
import unittest

from robot_grasp.so101 import early_open as e


def read(split):
    folder = Path("experiments/early_open")/split
    return (json.loads(gzip.decompress((folder/"runs.json.gz").read_bytes())),
            json.loads((folder/"summary.json").read_bytes()))


class EarlyOpenTests(unittest.TestCase):
    def test_no_early_trigger(self):
        quiet = [[0.,.01]]*95
        self.assertIsNone(e.trigger(quiet[:-1]))
        self.assertEqual(e.trigger(quiet),95)
        self.assertIsNone(e.trigger(quiet[:-1]+[[.011,0.]]))
        self.assertIsNone(e.trigger([[.5,.5]]*570+quiet[:5]))

    def test_archives(self):
        for split in e.SIZES:
            rows,summary = read(split)
            self.assertEqual(e.summarize(rows,split),summary)
            with self.assertRaises(ValueError):
                e.summarize(rows[::-1],split)

    def test_early_actions_and_prefix(self):
        row = next(x for x in read("dev")[0] if x["args"][-1]==210)
        self.assertTrue(e.verify(row)["trigger"])
        for key in ("first","forces","stop"):
            record = copy.deepcopy(row)
            r = record["runs"][1]
            if key=="first":
                r[key]["prefix"] = "changed"
            elif key=="forces":
                r[key][0][0] += 1.
            else:
                r[key] = False
            with self.assertRaises(ValueError):
                e.verify(record)

    def test_baseline_parity(self):
        args = ("box",38,36,6211000,210)
        base = e.late.simulate(*args)["runs"][1]
        pair = e.worker(args)
        self.assertEqual(base["trajectory"],pair["runs"][0]["trajectory"])
        result = e.verify(pair)
        self.assertTrue(result["late_collision"])
        self.assertTrue(result["early_safe"])

    def test_unaffected_success(self):
        for row in read("dev")[0]:
            if row["args"][-1]==90:
                self.assertEqual(*row["runs"])
                self.assertTrue(e.verify(row)["early_success"])
