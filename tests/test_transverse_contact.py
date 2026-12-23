import unittest
from types import SimpleNamespace
import numpy as np
from robot_grasp.so101 import transverse_contact as t

class TransverseContactTests(unittest.TestCase):
    def test_axis_and_sign(self):
        arm=SimpleNamespace(frame=np.diag([1.,-1.,-1.]))
        np.testing.assert_allclose(t.axis(arm,90),[0,1,0],atol=1e-12)
        np.testing.assert_array_equal(t.oriented_normal([1,0,0],True,np.eye(3)),[1,0,0])
        np.testing.assert_array_equal(t.oriented_normal([-1,0,0],False,np.eye(3)),[1,0,0])
    def test_measurement_gate(self):
        def lane(x,n):
            point=dict(N=.2,x_mm=x,z_mm=1,margin_mm=9-abs(x),normal=[0,1,0])
            return {"contact_windows":{w:[{"points":[[point],[point]]} for _ in range(n)] for w in t.WINDOWS}}
        self.assertTrue(t.matched(lane(1,5),lane(2,5),-.002)["hit"])
        self.assertFalse(t.matched(lane(1,5),lane(2,4),-.002)["hit"])
        self.assertFalse(t.matched(lane(1,5),lane(2,5),.002)["hit"])
    def test_cohort(self):
        self.assertFalse(set(t.SEEDS["dev"])&set(t.SEEDS["holdout"]))
        with self.assertRaisesRegex(ValueError,"incomplete"):t.summary([],"dev",t.DELTAS)

    def test_frozen_dev_rejects_new_collision_despite_net_gain(self):
        from experiments.so101_transverse_contact.archive import read

        result = t.summary(read("dev"), "dev", t.DELTAS)
        scores = result["overall"]
        minus = scores["minus"]
        self.assertGreater(minus["strict"], scores["extension"]["strict"])
        self.assertLess(minus["collision"], scores["extension"]["collision"])
        self.assertEqual(minus["new_collision"], 1)
        self.assertEqual(minus["hit"], minus["executed"])
        self.assertEqual(scores["plus"]["executed"], 3)
        self.assertIsNone(result["chosen"])
