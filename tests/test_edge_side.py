import json
import lzma
import unittest
from unittest.mock import patch

import numpy as np

from robot_grasp.so101 import edge_side as a


class SideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(lzma.decompress(p.read_bytes()))
                    for p in sorted((a.ROOT/"dev").glob("*.xz"))]

    def test_cameras(self):
        for key in ("front","back","top"):
            _,rot = a.camera(key)
            np.testing.assert_allclose(rot.T@rot,np.eye(3),atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(rot),1)

    def test_archive(self):
        actual = a.analyze(self.rows,"dev")
        self.assertEqual(actual,json.loads((a.ROOT/"dev/summary.json").read_bytes()))
        if actual["passed"]:
            a.guard(a.ROOT)
            with patch.object(a,"manifest",return_value={}):
                with self.assertRaises(ValueError):
                    a.guard(a.ROOT)
        else:
            with self.assertRaises(ValueError):
                a.guard(a.ROOT)

    def test_order_and_separation(self):
        self.assertTrue(set(a.SEEDS["dev"]).isdisjoint(a.SEEDS["holdout"]))
        self.assertTrue(set(a.ITEMS["dev"]).isdisjoint(a.ITEMS["holdout"]))
        with self.assertRaises(ValueError):
            a.analyze(self.rows[::-1],"dev")

    def test_only_requested_views(self):
        for row in self.rows[:8]:
            frames = row["frames"]
            result = a.decide(frames,"active")
            allowed = {"top":frames["top"], **{k:frames[k] for k in result["columns"]}}
            self.assertEqual(a.decide(allowed,"active"),result)
            self.assertLessEqual(len(allowed),2)

    def test_obstacle_counts(self):
        xyz = np.zeros((5,5,3))
        xyz[:]=[0.,-.043,.018]
        obs = dict(world=xyz,depth=np.ones((5,5)))
        c = dict(center=[0.,0.])
        self.assertEqual(a.choose(obs,c)[0],"back")
        obs["depth"][:]=0
        self.assertEqual(a.choose(obs,c)[0],"front")
