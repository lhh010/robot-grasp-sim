import unittest
from pathlib import Path

import numpy as np

from robot_grasp.so101 import three_grip as t


class ThreeGripTests(unittest.TestCase):
    def test_rule_and_missing(self):
        self.assertEqual(t.rule([None,None,None]),2)
        self.assertEqual(t.rule([.735,None,.735]),0)
        self.assertEqual(t.rule([.8,.8,None]),1)
        self.assertEqual(t.rule([.98,.98,None]),1)
        self.assertEqual(t.rule([1.05,1.05,None]),2)

    def test_disjoint_budget(self):
        self.assertFalse(set(t.DIMS["dev"]) & set(t.DIMS["holdout"]))
        self.assertFalse(set(t.SEEDS["dev"]) & set(t.SEEDS["holdout"]))
        self.assertEqual(len(t.DIMS["holdout"])*len(t.SEEDS["holdout"])*len(t.PHYSICS)*len(t.TARGETS),900)

    def test_softmax(self):
        p=t.softmax(np.asarray([[1000.,1001.,999.],[0.,0.,0.]]))
        np.testing.assert_allclose(p.sum(axis=1),1.)
        self.assertEqual(int(np.argmax(p[0])),1)

    def test_dev_archive_training(self):
        folder=Path("experiments/so101_three_grip/dev")
        rows=t.p.cal.load(folder)
        t.validate(rows,"dev")
        m=t.train(rows)
        self.assertEqual(m["contexts"],16*5)
        self.assertEqual(m["n"],16*5*t.DRAWS)
        self.assertEqual(m,t.train(rows))
        obs=rows[0]["input"]
        self.assertEqual(t.prediction(m,obs,[None]*3),2)

if __name__=="__main__":
    unittest.main()
