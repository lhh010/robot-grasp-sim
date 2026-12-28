import unittest
from pathlib import Path

import numpy as np

from robot_grasp.so101 import carry_intervention as v


class CarryInterventionTests(unittest.TestCase):
    args=("dev","box",35,36,6241000,145)

    def detector(self,rule,drop=()):
        d=v.Detector(self.args,rule)
        d.keep[:]=True
        d.keep[list(drop)]=False
        d.noise[:]=0
        d.gap[:]=0
        return d

    def rows(self):
        return [[i*10+1,"lift" if i<5 else "carry" if i<14 else "place",
                 .3 if i<5 else .01,.3 if i<5 else .01,0,40 if i<5 else 34,
                 0,0,0,0,0,False] for i in range(20)]

    def feed(self,d,rows):
        for i in range(len(rows)):
            d.update(rows[:i+1],50,201)
        return d.summary()

    def test_late_reference_and_causal_alarm(self):
        trace=self.rows()
        # Last two lift samples arrive at the first and second carry ticks,
        # first freeze has only one sample; grace recovers both.
        original=self.feed(self.detector("union",drop=(0,1,2)),trace)
        grace=self.feed(self.detector("grace",drop=(0,1,2)),trace)
        self.assertIsNone(original["reference_gap_mm"])
        self.assertEqual(grace["reference_gap_mm"],40)
        self.assertEqual(grace["reference_step"],71)
        self.assertEqual(grace["first"]["step"],81)
        self.assertEqual(grace["first"]["source_step"],61)

    def test_gap_missing_is_not_quiet(self):
        trace=self.rows()
        d=self.detector("grace",drop=tuple(range(5,20)))
        result=self.feed(d,trace)
        self.assertIsNone(result["first"])

    def test_agreement_and_place_gating(self):
        trace=self.rows()
        for row in trace[5:]:
            row[2:4]=[.3,.3]
        self.assertIsNotNone(self.feed(self.detector("grace"),trace)["first"])
        self.assertIsNone(self.feed(self.detector("agree"),trace)["first"])
        for row in trace[5:14]: row[5]=40
        self.assertIsNotNone(self.feed(self.detector("grace"),trace)["first"])
        self.assertIsNone(self.feed(self.detector("carry"),trace)["first"])
        self.assertIsNone(self.feed(self.detector("phase"),trace)["first"])

    def test_same_realization(self):
        for x,y in zip(v.channel(self.args),v.channel(self.args)):
            np.testing.assert_array_equal(x,y)

    def test_archived_pairs(self):
        root=Path("experiments/carry_intervention")
        if not (root/"holdout/summary.json").exists():
            self.skipTest("archive not collected yet")
        import json
        selection=v.score_rules(v.load(root/"calibration","dev"))
        self.assertEqual(selection,json.loads((root/"calibration/selection.json").read_bytes()))
        calibration={tuple(r["args"]):r for r in v.load(root/"calibration","dev")}
        for row in v.load(root/"dev","dev"):
            old=calibration[tuple(row["args"])]
            self.assertEqual(row["status"],old["status"])
            self.assertEqual(row["path"],old["path"])
            self.assertEqual(row["depth"],old["depth"])
            if row["runs"]:
                def physical(r): return {k:x for k,x in r.items() if k!="intervention"}
                self.assertEqual(physical(row["runs"][0]),physical(old["runs"][0]))
        for split in ("dev","holdout"):
            summary=v.summarize(v.load(root/split,split),v.MODES)
            self.assertEqual(summary,json.loads((root/split/"summary.json").read_bytes()))
            self.assertEqual(summary["rule"],selection["selected"])
