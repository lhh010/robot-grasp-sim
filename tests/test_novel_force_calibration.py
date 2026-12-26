import copy
from pathlib import Path
import unittest

import numpy as np

from robot_grasp.robots import novel_force_calibration as c


class ForceCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = c.load(Path("experiments/novel_force_calibration/dev"))

    def test_projection_order_and_direction(self):
        axis = np.array([1.,0.,0.])
        self.assertEqual(c.pad_projection(axis,False,axis),1.)
        self.assertEqual(c.pad_projection(-axis,True,axis),1.)
        self.assertEqual(c.pad_projection(axis,True,axis),0.)

    def test_disjoint(self):
        for table in (c.DIMS,c.SEEDS):
            self.assertTrue(set(table["dev"]).isdisjoint(table["holdout"]))

    def test_paired_window_and_drive(self):
        c.validate(self.rows,"dev")
        for row in self.rows:
            for arm in c.ARMS:
                for r in row["arms"][arm]["runs"]:
                    for samples in r["windows"].values():
                        np.testing.assert_allclose([x["drive"] for x in samples],r["grip"],atol=1e-10)

    def test_reject_unpaired_and_truncated(self):
        with self.assertRaises(ValueError):
            c.validate(self.rows[:-1],"dev")
        rows = copy.deepcopy(self.rows)
        runs = rows[0]["arms"]["panda"]["runs"]
        runs[1]["windows"]["close"].pop()
        with self.assertRaisesRegex(ValueError,"window"):
            c.validate(rows,"dev")
        runs[0]["initial"] = "different"
        with self.assertRaisesRegex(ValueError,"unpaired"):
            c.validate(rows,"dev")

    def test_interval_requires_both_arms_and_sides(self):
        pairs = [[[.3,.3],[.3,.3]],[[.1,0.],[.3,.3]]]
        self.assertEqual(c.shared_interval(pairs),dict(n=1,interval=[.3,.3]))
        self.assertIsNone(c.shared_interval([[[.3,.3],[.4,.4]]])["interval"])

    def test_observer_preserves_original_trial(self):
        obs = self.rows[0]["input"]
        item = c.pick.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
        e = c.Calibration("so101",item)
        e.nominal = c.pick.GRIP
        old = c.pick.trial(c.pick.Trial("so101",item),obs,"floor")
        self.assertEqual(old,c.pick.trial(e,obs,"floor"))
        self.assertEqual(old["status"],"executed")
