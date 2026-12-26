import unittest
from pathlib import Path

import numpy as np

from robot_grasp.robots import novel_mass_friction as n


class MassFrictionTests(unittest.TestCase):
    def test_disjoint_and_matrix(self):
        self.assertFalse(set(n.DIMS["dev"])&set(n.DIMS["holdout"]))
        self.assertFalse(set(n.SEEDS["dev"])&set(n.SEEDS["holdout"]))
        self.assertEqual(len(n.DOMAINS)*len(n.GRIPS)*len(n.ARMS),16)
        self.assertEqual(len(n.DIMS["holdout"])*len(n.SEEDS["holdout"]),60)

    def test_mass_and_inertia_only_target(self):
        item=n.pick.vision.Fixture("check","box",(53,26,21))
        for arm in n.ARMS:
            e=n.Trial(arm,item)
            masses=e.m.body_mass.copy()
            inertia=e.m.body_inertia.copy()
            friction=e.m.geom_friction.copy()
            n.configure(e,.1,1.)
            masses[e.body]*=2
            inertia[e.body]*=2
            friction[e.object_geom,0]=1.
            np.testing.assert_array_equal(e.m.body_mass,masses)
            np.testing.assert_array_equal(e.m.body_inertia,inertia)
            np.testing.assert_array_equal(e.m.geom_friction,friction)
            n.configure(e,.05,1.6)
            self.assertEqual(e.m.body_mass[e.body],.05)
            np.testing.assert_array_equal(e.m.body_inertia[e.body],e.inertia0)

    def test_nominal_exact_v088(self):
        obs=n.cal.load(Path("experiments/novel_force_calibration/dev"))[0]["input"]
        item=n.pick.vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
        for arm in n.ARMS:
            baseline=n.cal.Calibration(arm,item)
            baseline.reset_observation(obs)
            candidate=dict(obs["candidate"],tcp_z_guess_m=max(.013,obs["candidate"]["tcp_z_guess_m"]))
            paths,gate=baseline.plan_gate(candidate)
            self.assertEqual(gate["status"],"admitted")
            b=baseline.measure_grip(obs,paths,.46)
            e=n.Trial(arm,item)
            e.reset_observation(obs)
            p,g=e.plan_gate(candidate)
            self.assertEqual(g,gate)
            x=e.run_config(obs,p,.46,.05,1.6)
            self.assertEqual(b,{k:x[k] for k in b})
            self.assertTrue(all(z["friction"][:2]==[1.6,1.6] for z in x["contacts"] if z["kind"]!="other"))

    def test_archived_dev_integrity(self):
        rows=n.cal.load(Path("experiments/novel_mass_friction/dev"))
        n.validate(rows,"dev")
        with self.assertRaises(AssertionError):
            n.validate(rows[:-1],"dev")


if __name__=="__main__":
    unittest.main()
