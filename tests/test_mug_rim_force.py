import unittest

import numpy as np

from robot_grasp.so101.mug_rim_force import HOLDOUT, DEV, compare, make_trial, project_z, utilization


class MugForceTest(unittest.TestCase):
    def test_projection_uses_signed_contact_order(self):
        frame = np.array([[0.,0.,1.], [1.,0.,0.], [0.,1.,0.]])
        f = np.array([2.,3.,4.,0.,0.,0.])
        self.assertEqual(project_z(f,frame,True), (2.,0.))
        self.assertEqual(project_z(f,frame,False), (-2.,0.))
        self.assertEqual(project_z(f,np.eye(3),True), (0.,4.))

    def test_cone_includes_rolling_and_handles_frictionless_contacts(self):
        f = np.array([1.,.6,0.,0.,.8,0.])
        np.testing.assert_allclose(utilization(f,6,[1.]*5), 1.)
        np.testing.assert_allclose(utilization(f,3,[1.]*2), .6)
        self.assertIsNone(utilization(f,1,[]))

    def test_model_changes_only_toe_sliding_coefficients(self):
        base, new = make_trial(None), make_trial(1.8)
        base.reset(DEV[0])
        new.reset(DEV[0])
        np.testing.assert_array_equal(base.m.geom_pos, new.m.geom_pos)
        np.testing.assert_array_equal(base.m.geom_size, new.m.geom_size)
        np.testing.assert_array_equal(base.m.body_mass, new.m.body_mass)
        changed = np.argwhere(base.m.geom_friction != new.m.geom_friction)
        self.assertEqual(changed.tolist(), [[int(k), 0] for k in sorted(new.toes)])

    def test_paired_probe_resolves_overrides_and_records_active_contact(self):
        self.assertTrue(set(HOLDOUT).isdisjoint(DEV))
        body, body_h, rim, rim_h = compare(DEV[0])
        self.assertTrue(body["clean_upright"])
        self.assertTrue(body_h["clean_upright"])
        for row,mu in ((rim,1.38),(rim_h,1.8)):
            self.assertTrue(row["contact"]["verified_rim"])
            self.assertTrue(row["airborne_loss"])
            self.assertFalse(row["clean_upright"])
            self.assertTrue(row["pre_loss_force_window"])
            self.assertIn(mu, {c[4][0] for c in row["resolved_contacts"] if c[2]})


if __name__ == "__main__":
    unittest.main()
