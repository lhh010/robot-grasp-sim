import unittest
import numpy as np
from robot_grasp.so101 import balanced_lift as b


class BalancedTests(unittest.TestCase):
    def test_progress(self):
        path=np.tile(np.arange(576.)[:,None],(1,5))
        q=b.retime(path)
        np.testing.assert_array_equal(q[[0,-1]],path[[0,-1]])
        np.testing.assert_allclose(q+q[::-1],575.,rtol=0,atol=1e-10)
        self.assertGreater(np.diff(q,axis=0).min(),.679)
        self.assertGreater(abs(q-path).max(),1.)
        with self.assertRaises(ValueError):
            b.retime(path[:-1])

    def test_pair(self):
        args=b.jobs()[0]
        self.assertEqual(len(set(b.jobs())),12)
        row=dict(args=args,frames=["a"])
        with self.assertRaisesRegex(ValueError,"frames"):
            b.check(dict(stock=row,balanced=dict(row,frames=["b"])),args)
        with self.assertRaises(ValueError):
            b.summarize([])

    def test_loss_denies(self):
        row=dict(outcome=dict(strict=True,released=True,alarm=False,stop=False),
                 early_open=None,loss=dict(phase="carry"))
        self.assertFalse(b.safe(row))
        self.assertTrue(b.safe(dict(row,loss=None)))
