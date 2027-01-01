import unittest
import numpy as np
from robot_grasp.so101 import contact_transfer as t


class TestTransfer(unittest.TestCase):
    def test_timing(self):
        self.assertEqual(sum(t.drive("push",i)>0 for i in range(1600)),40)
        self.assertEqual(t.drive("press",900),.08)
        self.assertEqual(t.drive("overlap",900),0.)

    def test_guard(self):
        self.assertTrue(t.guard(True,8))
        for x in (np.nan,9,None,-1):
            self.assertIsNone(t.guard(True,x))
        self.assertIsNone(t.guard(None,0))
        self.assertFalse(t.guard(False,2))

    def test_contact_is_not_load(self):
        for scene in ("gap","press","overlap"):
            row=t.simulate(("dev","box",34,43,9889000,135,scene))
            window=np.array(row["forces"])[800:][t.WINDOW]
            self.assertEqual(bool(window[:,0].max()>0),scene!="gap")
            self.assertAlmostEqual(window[:,1].mean(),20 if scene=="overlap" else 0,delta=.2)

    def test_cohort(self):
        self.assertEqual(len(set(t.jobs("dev"))),96)
        self.assertEqual(len(set(t.jobs("holdout"))),480)
        with self.assertRaises(ValueError):
            t.analyze([], "dev", [])
