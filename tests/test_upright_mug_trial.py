import unittest

from robot_grasp.so101.mug_upright_gate import control_pose
from robot_grasp.so101.upright_mug_trial import CENTER, DEV, HOLDOUT, run_case


class UprightMugTests(unittest.TestCase):
    def test_side_rest_passes_legacy_pose_only_but_not_upright_gate(self):
        upright = control_pose(False)
        side = control_pose(True)
        self.assertTrue(upright["settled"]["upright_bottom_supported"])
        self.assertTrue(side["legacy_pose_checks"])
        self.assertFalse(side["settled"]["upright_bottom_supported"])

    def test_body_grasp_provides_clean_upright_reference(self):
        (r,) = run_case((4900202, (CENTER,)))
        self.assertTrue(r["success"])
        self.assertTrue(r["clean_upright"])
        self.assertFalse(r["complete_handle"])
        self.assertEqual(r["settled"]["samples"],50)
        self.assertTrue(set(DEV).isdisjoint(HOLDOUT))
