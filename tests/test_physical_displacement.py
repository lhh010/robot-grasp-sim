import json
import lzma
import unittest
import numpy as np

from robot_grasp.so101 import physical_displacement as p


class PhysicalDisplacementTests(unittest.TestCase):
    def test_cohorts(self):
        self.assertEqual(len(p.jobs("dev")),96)
        self.assertEqual(len(p.jobs("holdout")),288)
        self.assertFalse(set(p.SEEDS["dev"])&set(p.SEEDS["holdout"]))

    def test_equal_total(self):
        self.assertEqual(sum(p.q.PAIRS[0]),sum(p.q.PAIRS[1]))

    def test_yaw_alias_veto(self):
        # 155g eccentric item with a hidden 6mm projected COM displacement.
        # A motion-only solve falsely reads the heavy item as light.
        delta=np.array([[0.,0.],[50.,0.]])
        cop=np.array([(8*50+155*6)/163,0.])
        self.assertIs(p.a.solve([163.,163.],delta,cop,True)["protected"],True)
        b=p.upper_mass([163.,163.],delta,cop,True)
        self.assertIsNone(b["vote"])
        self.assertGreaterEqual(b["upper"],155.)

    def test_conditional_bound(self):
        # Worst-direction errors projected through a known valid mixture.
        delta=np.array([[0.,0.],[50.,0.]])
        for mass in (135,155):
            f=mass/163
            for t in (-8.,0.,8.):
                cop=np.array([f*t+(1-f)*50,0.])
                r=p.upper_mass([163.,163.],delta,cop,True)
                if r["upper"] is not None:
                    self.assertGreaterEqual(r["upper"]+1e-9,mass)

    def test_boundary_and_short(self):
        self.assertIsNone(p.upper_mass([163,163],np.array([[0.,0.],[3,0.]]),np.array([1.,0.]),True)["vote"])
        self.assertIsNone(p.upper_mass([163,163],np.array([[0.,0.],[50,0.]]),np.array([8.,0.]),False)["vote"])

    def test_missing_mass(self):
        self.assertIsNone(p.upper_mass([None,163],np.array([[0.,0.],[50,0.]]),np.array([8.,0.]),True)["vote"])

    def test_rotation_sign_invariance(self):
        self.assertAlmostEqual(p.rotation_change([1,0,0,0],[-1,0,0,0]),0.)
        self.assertAlmostEqual(p.rotation_change([1,0,0,0],[0,0,0,1]),180.)

    def test_smoke_actual_contact(self):
        row=json.loads(lzma.decompress((p.ROOT/"smoke-raw.xz").read_bytes()))
        result=json.loads((p.ROOT/"smoke.json").read_bytes())
        self.assertGreater(sum(z[0]>0 for z in row["trace"]),0)
        self.assertEqual(len(row["before"]["contacts"]),800)
        self.assertEqual(len(row["after"]["contacts"]),800)
        self.assertEqual(result["pusher_target_steps"],0)
        self.assertEqual(result["post_contact_steps"],0)
        self.assertEqual(result["post_external"],0)
        self.assertGreater(result["actual_mm"],0)
        self.assertLess(result["actual_mm"],row["command_mm"])


if __name__=="__main__":
    unittest.main()
