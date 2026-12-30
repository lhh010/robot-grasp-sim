import unittest

import numpy as np

from robot_grasp.so101 import tactile_timing as m


class TimingTests(unittest.TestCase):
    def test_causal_indices(self):
        trace = [[0, "lower", 0,0,0,0], [10,"close",1,2,0,20], [20,"lift",1,2,0,20],
                 [30,"lift",1,2,0,20], [40,"lift",3,4,0,20]]
        ch = ([False]+[True]*4, np.zeros((5,2)), np.arange(5))
        self.assertIsNone(m.extract(trace, 49, ch))
        self.assertEqual(m.extract(trace, 50, ch), [22,1,1,0,2,0])

    def test_block_both(self):
        a = ("holdout","box",34,36,1,135)
        self.assertFalse(m.independent(a, ("holdout","box",34,36,2,155)))
        self.assertFalse(m.independent(a, ("holdout","box",35,37,1,155)))
        self.assertTrue(m.independent(a, ("holdout","box",35,37,2,155)))

    def test_missing_is_heavy(self):
        self.assertEqual(m.predict((), None, [], 0), 155)
        with self.assertRaises(ValueError):
            m.predict((), [0.]*6, [], 0)

    def test_known_labels(self):
        a = ("holdout", "box", 43, 45, 1, 155)
        cohort = [(("holdout", "box", 38, 40, i+2, 135), [1.]*6) for i in range(15)]
        cohort += [(a, [0.]*6)]*20
        self.assertEqual(m.predict(a, [0.]*6, cohort, 2), 135)
