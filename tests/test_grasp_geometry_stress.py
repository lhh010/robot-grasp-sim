import unittest
import numpy as np

from robot_grasp.robots.continuous_transfer import OUT, TARGET, context, infer
from robot_grasp.so101.fast_slip import FastSlipTrial
from robot_grasp.so101.grasp_geometry_stress import DEV, HOLDOUT, GEOMETRIES, GeometryTrial, lock_from_dev


class GeometryStressTests(unittest.TestCase):
    def test_zero_shift_matches_existing_controller(self):
        ordinary = FastSlipTrial(TARGET, "mug")
        geometry = GeometryTrial(TARGET, "mug")
        for e in (ordinary, geometry):
            e.reset(4450100)
        obs = ordinary.observe()
        with np.load(OUT / "actors.npz", allow_pickle=False) as f:
            action = infer(context(TARGET, "mug", obs["pick_xy_m"], obs["yaw_deg"]),
                           dict(f), "adapt_15")
        self.assertEqual(ordinary.assay(action, "learned", 1.),
                         geometry.assay(action, "learned", 1.))

    def test_lock_abstains_if_no_tested_offset_succeeds(self):
        rows = [dict(item=i, height_offset_mm=z, yaw_offset_deg=y, success=False,
                     reason="collision", loaded_desk_contact_in_carry=True)
                for i in ("bottle", "mug") for z, y in GEOMETRIES for _ in DEV]
        self.assertEqual(lock_from_dev(rows), {"bottle": [0, 0], "mug": [0, 0]})
        self.assertTrue(set(DEV).isdisjoint(HOLDOUT))
