import copy
import json
import lzma
from pathlib import Path
import unittest

from robot_grasp.so101 import relief_amplitude as r

ROOT = Path("experiments/relief_amplitude")


class AmplitudeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads(lzma.decompress((ROOT/"history.json.xz").read_bytes()))

    def test_opposing_historical_cases(self):
        self.assertEqual([tuple(x["args"]) for x in self.rows],list(r.HISTORY))
        self.assertEqual(r.summarize(self.rows),json.loads((ROOT/"history.json").read_bytes()))
        large,small = self.rows
        self.assertGreater(large["runs"][1]["motion"]["rise_mm"],2)
        self.assertLess(large["runs"][2]["motion"]["rise_mm"],1)
        self.assertGreater(small["runs"][2]["motion"]["xy_mm"],5)
        self.assertTrue(r.v.safe(small["runs"][1]))
        self.assertFalse(r.v.safe(small["runs"][2]))

    def test_command_and_coverage(self):
        for key in ("step","target","samples"):
            row = copy.deepcopy(self.rows[0])
            b = row["runs"][2]
            if key=="samples":
                b["motion"]["samples"] -= 1
            elif key=="step":
                b["relief"]["candidate"]["step"] += 1
            else:
                b["relief"]["command"]["actual"][1] += .01
                b["relief"]["applied"][1] += .01
            with self.assertRaises(ValueError):
                r.verify(row)

    def test_independent_assignment(self):
        self.assertFalse(set(r.SEEDS["dev"])&set(r.SEEDS["holdout"]))
        self.assertFalse(set(r.base.SEEDS["holdout"])&set(r.SEEDS["holdout"]))
        self.assertEqual(len(set(r.jobs("holdout"))),480)

    def test_physical_triple(self):
        row = r.simulate(("dev","box",53,54,6321000,145))
        r.verify(row)
        self.assertFalse(r.v.safe(row["runs"][0]))
        self.assertTrue(r.v.safe(row["runs"][2]))

    def test_archive(self):
        for split in r.SIZES:
            rows = r.load(ROOT/split,split)
            summary = json.loads((ROOT/split/"summary.json").read_bytes())
            self.assertEqual(r.summarize(rows),summary)
