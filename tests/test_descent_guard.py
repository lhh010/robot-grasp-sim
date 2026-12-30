import unittest

import numpy as np

from robot_grasp.so101 import descent_guard as g


class GuardTests(unittest.TestCase):
    def test_joint_threshold(self):
        self.assertTrue(g.eligible(35.,32.,[0.,.24]))
        self.assertFalse(g.eligible(None,0.,[0.,0.]))
        self.assertFalse(g.eligible(35.,32.,[0.,.25]))
        self.assertFalse(g.eligible(35.,32.01,[0.,0.]))
        self.assertFalse(g.eligible(35.,31.,[0.,np.nan]))

    def detector(self,active,place=160):
        d=g.Detector(g.jobs("dev")[0],"phase",{"carry":40,"place":place},active)
        d.noise[:]=0
        d.gap[:]=0
        d.keep[:]=True
        return d

    def play(self,d):
        trace=[]
        for i in range(8):
            trace.append([1+i*10,"carry" if i<4 else "place",.12,.15,0,35. if i<4 else 31.])
            d.update(trace,0,d.planned["place"])
            if i<6:
                self.assertIsNone(d.hit)
        return d

    def test_delivery_and_shadow(self):
        d=self.play(self.detector(True))
        self.assertEqual((d.first["source_step"],d.first["step"],d.first["usable"]),(41,61,62))
        other=self.play(self.detector(False))
        self.assertEqual(other.hit,d.hit)
        self.assertIsNone(other.first)

    def test_cutoff_and_missing(self):
        self.assertIsNone(self.play(self.detector(True,82)).first)
        d=self.detector(True)
        d.keep[:4]=False
        self.assertIsNone(self.play(d).hit)
        d=self.detector(True)
        d.keep[4:]=False
        self.assertIsNone(self.play(d).hit)

    def test_cohort(self):
        self.assertEqual(len(set(g.jobs("holdout"))),128)
        self.assertFalse(set(g.SEEDS["holdout"]) & set(g.a.SEEDS["holdout"]))
