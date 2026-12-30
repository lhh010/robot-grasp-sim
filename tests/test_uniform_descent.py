import unittest
from types import SimpleNamespace

import numpy as np

from robot_grasp.so101 import uniform_descent as u


class UniformTests(unittest.TestCase):
    def test_linear(self):
        path=np.column_stack([np.arange(576.),np.ones(576)])
        for n in u.STEPS.values():
            new=u.resample(path,n)
            np.testing.assert_allclose(np.diff(new[:,0]),575/n)
            np.testing.assert_array_equal(new[[0,-1]],path[[0,-1]])

    def test_original_and_slow(self):
        path=np.random.default_rng(11).normal(size=(576,5))
        np.testing.assert_array_equal(path,u.resample(path,575))
        np.testing.assert_allclose(u.p.slow_path(path),u.resample(path,1150))

    def test_sanity_checks(self):
        arm=SimpleNamespace(lo=np.array([-1]),hi=np.array([1]),lead=.1)
        path=np.array([[0.],[.9]])
        with self.assertRaises(ValueError):
            u.diagnostics(arm,path,path)
        with self.assertRaises(ValueError):
            u.resample(np.array([[0.],[np.nan]]),10)
        with self.assertRaises(ValueError):
            u.resample(path,0)

    def test_inputs(self):
        self.assertEqual(len(set(u.jobs("holdout"))),96)
        self.assertFalse(set(u.SEEDS["holdout"]) & set(u.SEEDS["dev"]))
