import copy
import json
from pathlib import Path
import unittest

from robot_grasp.so101 import load_relief as r

ROOT = Path("experiments/load_relief")


class LoadReliefTests(unittest.TestCase):
    def test_bilateral_packets(self):
        p = dict(force=[.3,.3],gap_mm=57)
        self.assertTrue(r.evidence([p,p]))
        for other in (dict(p,force=[.29,1.]),dict(p,gap_mm=58)):
            self.assertFalse(r.evidence([other,p]))
            self.assertFalse(r.evidence([p,other]))
        self.assertFalse(r.evidence([p]))

    def test_splits(self):
        self.assertTrue(set(r.SEEDS["dev"]).isdisjoint(r.SEEDS["holdout"]))
        self.assertTrue(set(r.SIZES["dev"]).isdisjoint(r.SIZES["holdout"]))
        self.assertEqual(len(set(r.jobs("holdout"))),720)
        self.assertEqual(len(set(r.jobs("dev"))),96)

    def test_every_archive(self):
        for split in r.SIZES:
            root = ROOT/split
            rows = r.load(root,split)
            self.assertEqual(r.summarize(rows),json.loads((root/"summary.json").read_bytes()))

    def test_unchanged_stock_and_actuation(self):
        args = ("dev","cylinder",50,49,6291000,145)
        original = r.g.simulate(args)["runs"][1]
        pair = r.simulate(args)
        r.verify(pair)
        a,b = pair["runs"]
        self.assertEqual(original,{k:x for k,x in a.items() if k!="relief"})
        self.assertIsNone(a["relief"]["command"])
        self.assertIsNotNone(b["relief"]["command"])
        self.assertLess(b["relief"]["end_desk_N"],a["relief"]["end_desk_N"])
        self.assertFalse(b["success"])
        for key in ("applied","prefix","source"):
            bad = copy.deepcopy(pair)
            z = bad["runs"][1]["relief"]
            if key=="applied":
                z[key][0] += .01
            elif key=="prefix":
                z["candidate"][key] = "changed"
            else:
                z["candidate"]["packets"][-1][key] += 10
            with self.assertRaises(ValueError):
                r.verify(bad)

    def test_no_intervention_parity(self):
        row = r.simulate(("dev","box",37,35,6311000,90))
        r.verify(row)
        self.assertEqual(*row["runs"])
        row["runs"][1]["gap"] += .01
        with self.assertRaises(ValueError):
            r.verify(row)
