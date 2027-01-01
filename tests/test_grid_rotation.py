import unittest
import numpy as np

from robot_grasp.so101 import grid_rotation as g


class TestRotation(unittest.TestCase):
    def test_unknown_poses(self):
        rng = np.random.default_rng(100)
        points = np.array(list(g.positions()))
        for _ in range(40):
            origin,angle = rng.uniform(-5,5,2),rng.uniform(-30,30)
            ids = np.floor(((points-origin)@g.rotation(angle)+52)/g.PITCH)
            obs = points+rng.uniform(-.7,.7,points.shape)
            fits = g.locate([(x,i,100.) for x,i in zip(obs,ids)])
            self.assertTrue(g.contains(fits,origin,angle))
            bounds = np.array([[-20.,-20.],[20.,20.]])
            ideal = g.select_region(bounds,g.exact(origin,angle),True)
            robust = g.select_region(bounds,fits)
            self.assertIsNotNone(robust)
            self.assertFalse((ideal&~robust).any())

    def test_reject(self):
        self.assertIsNone(g.locate([]))
        self.assertIsNone(g.locate([([0,0],[1,2],None)]*25))
        self.assertIsNone(g.locate([([0,0],[1,-1],100)]*25))
        self.assertIsNone(g.select_region(np.array([[-40,-40],[40,40]]),g.exact([0,0],25),True))

    def test_independent(self):
        self.assertEqual(len(set(g.jobs("holdout"))),360)
        self.assertEqual(len(set(g.jobs("dev"))),72)
        with self.assertRaises(ValueError):
            g.analyze([], "dev", [])
