import copy
from pathlib import Path
import unittest

from robot_grasp.so101 import novel_timing as t


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = t.h.load(Path("experiments/so101_novel_timing/dev"))

    def test_disjoint_grid(self):
        self.assertTrue(set(t.SEEDS["dev"]).isdisjoint(t.SEEDS["holdout"]))
        self.assertTrue(set(t.DIMS["dev"]).isdisjoint(t.DIMS["holdout"]))
        self.assertEqual(set(t.TIMES.values()), {(a,b) for a in (1.15,.92) for b in (1.50,1.20)})

    def test_original_plan_and_outcome(self):
        obs = self.rows[0]["input"]
        item = t.h.vision.Fixture(obs["identity"], "box", tuple(obs["dimensions_mm"]))
        pair = t.h.heights(obs["candidate"])["baseline"]
        old, new = t.h.FactorTrial(item), t.TimingTrial(item)
        self.assertEqual(t.h.trial(old,obs,pair), t.h.trial(new,obs,pair))
        self.assertEqual(old.audit["preplace_prefix"], new.audit["preplace_prefix"])

    def test_corrupt_unchanged_phase(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["values"]["lift"]["audit"]["phases"]["carry"][1] = "changed"
        with self.assertRaises(AssertionError):
            t.validate(rows,"dev")
        with self.assertRaises(ValueError):
            t.validate(self.rows[:-1],"dev")

    def test_no_netting_safety_regressions(self):
        c = t.compare(self.rows,"baseline","baseline")
        self.assertFalse(t.eligible(c))
        c["strict"]["new"] = 3
        self.assertTrue(t.eligible(c))
        for key in c:
            d = copy.deepcopy(c)
            d[key]["removed" if key=="strict" else "new"] = 1
            self.assertFalse(t.eligible(d))

    def test_dev_does_not_promote_faster_motion(self):
        result = t.summarize(self.rows,"dev")
        self.assertIsNone(result["selected"])
        self.assertEqual(result["contrasts"]["baseline->lift"]["strict"]["removed"],3)
