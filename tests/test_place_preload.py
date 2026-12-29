import copy
import json
from pathlib import Path
import unittest

from robot_grasp.so101 import place_preload as p
from robot_grasp.so101 import preload_touch as touch

ROOT = Path("experiments/place_preload")


class PreloadTests(unittest.TestCase):
    def test_delayed_adjacent_evidence(self):
        trace = [[s,"place",2.1,0.] for s in (1,11,21)]
        noise = [[0.,0.]]*3
        self.assertIsNone(touch.first_high(trace,[True]*3,noise,30))
        self.assertIsNone(touch.first_high(trace,[True,False,True],noise,60))
        hit = touch.first_high(trace,[True]*3,noise,31)
        self.assertEqual(hit,dict(sources=[1,11],usable=32))

    def test_two_independent_load_conditions(self):
        x = dict(downward_N=1.01,desk_z_N=3.)
        self.assertTrue(p.preload(x,145))
        self.assertFalse(p.preload(dict(x,downward_N=1.),145))
        self.assertFalse(p.preload(dict(x,desk_z_N=2.),145))

    def test_alarm_or_early_stop_excluded(self):
        for stopped in (True,False):
            for abort in (None,{"step":2000}):
                x = dict(stop=stopped,intervention=dict(abort=abort))
                self.assertEqual(p.eligible(x),not stopped and abort is None)

    def test_archive(self):
        for split in p.SIZES:
            rows = p.load(ROOT/split,split)
            self.assertEqual(p.summarize(rows),json.loads((ROOT/split/"summary.json").read_bytes()))
            self.assertEqual(touch.report(rows),json.loads((ROOT/(split+"_touch.json")).read_bytes()))
            self.assertEqual(len(rows),32 if split=="dev" else 240)

    def test_changed_solve_or_trajectory(self):
        rows = p.load(ROOT/"dev","dev")
        row = next(x for x in rows if len(x["runs"])==2)
        for field in ("step","solve_time","trajectory","normal_N"):
            bad = copy.deepcopy(row)
            b = bad["runs"][1]
            if field=="trajectory":
                b[field] = "changed"
            elif field=="normal_N":
                b["series"][-1][field][0] += 1
            else:
                b["series"][0][field] += 1
            with self.assertRaises(ValueError):
                p.verify(bad)

    def test_physical_pair(self):
        rows = p.load(ROOT/"dev","dev")
        case = next(x for x in rows if len(x["runs"])==2 and not x["runs"][0]["released"])
        replay = p.simulate(tuple(case["args"]))
        p.verify(replay)
        self.assertEqual(len(replay["runs"]),2)
        self.assertTrue(p.measure(replay)["preload"])
