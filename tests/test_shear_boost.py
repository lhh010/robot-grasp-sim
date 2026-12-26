import copy
from pathlib import Path
import unittest

from robot_grasp.robots import shear_boost as b


class ShearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = b.p.cal.load(Path("experiments/shear_boost/dev"))

    def test_rule_time_and_threshold(self):
        self.assertFalse(b.boost([2.,2.,.735,.735,1.]))
        self.assertTrue(b.boost([0.,0.,.74,.74,0.]))
        for samples in ([1.]*4,[1.]*6,[1.]*4+[float("nan")],[-.01]*5):
            with self.assertRaises(ValueError):
                b.boost(samples)

    def test_assigned_success_not_just_lift(self):
        result = b.summarize(self.rows,"dev")
        self.assertEqual(result["all"]["modes"]["low"]["lift"],64)
        self.assertEqual(result["all"]["paired"]["low"]["strict"],dict(new=16,removed=0))
        self.assertEqual(result["all"]["modes"]["shear"]["high_count"],32)
        self.assertEqual(result["by_physics"]["50g_mu1.0"]["modes"]["shear"]["high_count"],0)

    def test_window_and_timing(self):
        for field,value in (("shear_N",[1.]*5),("high_steps",1851),("end_grip",.60)):
            rows = self.rows.copy()
            rows[0] = copy.deepcopy(rows[0])
            rows[0]["arms"]["so101"]["values"]["100g_mu1.0"][2][field] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                b.validate(rows,"dev")

    def test_noop_trajectory(self):
        rows = self.rows.copy()
        rows[0] = copy.deepcopy(rows[0])
        rows[0]["arms"]["so101"]["values"]["50g_mu1.6"][2]["result"]["trajectory_sha256"] = "x"
        with self.assertRaises(ValueError):
            b.validate(rows,"dev")

    def test_physical_prefix(self):
        obs = self.rows[0]["input"]
        item = b.p.pick.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
        physics = {"100g_mu1.0":(.1,1.)}
        trial = b.ShearTrial("so101",item)
        low,adaptive = b.p.run_arm(trial,obs,physics=physics,grips=("low","shear"))["values"]["100g_mu1.0"]
        self.assertEqual(low["windows"],adaptive["windows"])
        self.assertEqual(low["shear_N"],adaptive["shear_N"])
        self.assertEqual(adaptive["high_steps"],1850)
        self.assertNotEqual(low["result"]["trajectory_sha256"],adaptive["result"]["trajectory_sha256"])

    def test_reject_counts(self):
        counts = b.describe([[None]*3])
        for m in b.MODES:
            self.assertEqual(counts["modes"][m]["reject"],1)
            self.assertEqual(counts["modes"][m]["strict"],0)
