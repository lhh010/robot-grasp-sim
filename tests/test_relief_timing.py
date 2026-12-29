import copy
import json
import lzma
from pathlib import Path
import unittest

from robot_grasp.so101 import relief_timing as t

ROOT = Path("experiments/relief_timing")


class TimingTests(unittest.TestCase):
    def test_all_previous_triggers(self):
        rows = t.summarize(ROOT)
        self.assertEqual(rows,json.loads((ROOT/"summary.json").read_bytes()))
        for split in ("history","dev","holdout"):
            selected = [x for x in rows if x["source"]==split]
            self.assertEqual(len(selected),12 if split=="holdout" else 2)
        self.assertEqual(sum(bool(x["breach"]) for row in rows for x in row["outcomes"].values()),3)

    def test_near_deadline(self):
        small = t.summarize(ROOT)[1]["outcomes"]["half"]
        self.assertEqual(small["after_onset_lead_ms"],2)
        self.assertGreater(small["after_onset"]["packet"]["source"],small["onset"])
        self.assertEqual(small["after_onset"]["step"],small["after_onset"]["packet"]["arrival"]+1)
        self.assertLessEqual(small["pair"]["step"],small["onset"])

    def test_missing_or_changed_record(self):
        _,row = next(t.sources())
        run = row["runs"][1]
        data = json.loads(lzma.decompress((ROOT/"00.json.xz").read_bytes()))["samples"][1]
        for key in ("missing","force","motion"):
            bad = copy.deepcopy(data)
            if key=="missing":
                bad.pop()
            elif key=="force":
                next(x for x in bad if x[0]%10==1)[5] += 1
            else:
                bad[0][1] += 10
            with self.assertRaises(ValueError):
                t.analyze(row["args"],run,bad)

    def test_no_future_or_missing_packet(self):
        _,row = next(t.sources())
        run = row["runs"][0]
        n = run["relief"]["candidate"]["step"]
        trace = run["telemetry"]["trace"]
        first,pair = t.opportunities(row["args"],trace,n,run["steps"])
        self.assertEqual(t.opportunities(row["args"],trace,n,first["step"]-1),(None,None))
        self.assertGreater(pair["step"],first["step"])
        self.assertTrue(all(p["source"]>n and p["arrival"]<pair["step"] for p in pair["packets"]))
