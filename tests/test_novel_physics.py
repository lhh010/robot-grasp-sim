import copy
from pathlib import Path
import unittest

import numpy as np

from robot_grasp.robots import novel_physics as p


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = p.cal.load(Path("experiments/novel_physics/dev"))

    def test_splits_and_physics(self):
        for table in (p.SEEDS,p.DIMS):
            self.assertTrue(set(table["dev"]).isdisjoint(table["holdout"]))
        self.assertEqual(set(p.PHYSICS.values()), {(g,u) for g in (.05,.1) for u in (1.,1.6)})
        p.validate(self.rows,"dev")

    def test_mass_round_trip_does_not_accumulate(self):
        e = p.PhysicalTrial("so101",p.pick.fixtures("dev")[0])
        for mass in (.1,.1,.05):
            e.configure(mass,1.)
            np.testing.assert_allclose(e.m.body_inertia[e.body],e.base_inertia*(mass/.05))
            self.assertEqual(e.m.geom_friction[e.desk,0],1.6)
            self.assertEqual(e.m.geom_friction[e.object_geom,0],1.)

    def test_corrupted_physics_rejected(self):
        for k,v in [("mass",.08),("inertia",[0.,0.,0.]),("mixed",{}),("initial","changed")]:
            rows = self.rows.copy()
            rows[0] = copy.deepcopy(rows[0])
            rows[0]["arms"]["panda"]["values"]["100g_mu1.0"][0][k] = v
            with self.subTest(k=k),self.assertRaises(ValueError):
                p.validate(rows,"dev")

    def test_rejected_cases_count(self):
        x = p.group([(None,None)])
        self.assertEqual(x["n"],1)
        self.assertEqual(x["oracle"],0)
        self.assertEqual(x["0.46"]["reject"],1)

    def test_all_lifts_are_not_all_successes(self):
        s = p.describe(self.rows)["so101"]["100g_mu1.0"]
        self.assertEqual(s["0.6"]["lift"],16)
        self.assertEqual(s["0.6"]["strict"],0)
        self.assertEqual(s["oracle"],0)
        self.assertGreater(s["paired"]["release_failure"]["new"],0)

    def test_calibration_reference_same_fixture(self):
        obs = self.rows[0]["input"]
        item = p.pick.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
        e = p.PhysicalTrial("so101",item)
        e.configure(.05,1.6)
        baseline = p.cal.Calibration("so101",item)
        e.nominal = baseline.nominal = .46
        r1 = p.pick.trial(e,obs,"floor")
        r2 = p.pick.trial(baseline,obs,"floor")
        self.assertEqual(r1,r2)
        self.assertEqual(e.windows,baseline.windows)
        self.assertEqual(e.mixed,{"box_finger":1.6,"box_desk":1.6})
