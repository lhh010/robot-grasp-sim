import copy
from pathlib import Path
import unittest

from robot_grasp.robots import heavy_timing as h


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = h.p.cal.load(Path("experiments/heavy_timing/dev"))

    def test_splits_and_coverage(self):
        for table in (h.DIMS,h.SEEDS):
            self.assertTrue(set(table["dev"]).isdisjoint(table["holdout"]))
        h.validate(self.rows,"dev")
        with self.assertRaises(ValueError):
            h.validate(self.rows[:-1],"dev")

    def test_detect_schedule_errors(self):
        for k,v in (("mode","late75"),("target",.75),("after",1849)):
            rows = self.rows.copy()
            rows[0] = copy.deepcopy(rows[0])
            h.runs(rows[0])[1][k] = v
            with self.subTest(k=k),self.assertRaises(ValueError):
                h.validate(rows,"dev")

    def test_count_changes(self):
        result = h.summarize(self.rows,"dev")
        self.assertEqual(result["oracle"],8)
        for name,report in result["comparisons"].items():
            a,z = name.split("_to_")
            for metric,d in report["paired"].items():
                self.assertEqual(d["new"]-d["removed"],
                                 result["modes"][z][metric]-result["modes"][a][metric])

    def test_same_late_action_as_transfer(self):
        from robot_grasp.robots.shear_transfer import BranchTrial
        obs = self.rows[0]["input"]
        item = h.p.pick.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
        def replay(trial,mode):
            result = h.p.run_arm(trial("so101",item),obs,physics={h.KEY:(.11,1.)},grips=(mode,))
            return result["values"][h.KEY][0]["result"]
        self.assertEqual(replay(h.TimingTrial,"late75"),replay(BranchTrial,"always"))
