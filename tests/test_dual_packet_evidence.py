import json
from pathlib import Path
import unittest

import numpy as np
from robot_grasp.so101 import dual_packet_evidence as d


class DualPacketTests(unittest.TestCase):
    def test_first_pair_deadline_and_future(self):
        trace=[[i,"place",3.,1.,0.,float(i)] for i in (1,11,21,31,41)]
        keep=[True,False,True,True,True];noise=np.zeros((5,2));gap=np.array([0.,0.,.4,-.3,999.])
        self.assertIsNone(d.first_pair(trace,keep,noise,gap,50))
        pair=d.first_pair(trace,keep,noise,gap,51)
        self.assertEqual(pair["usable"],52)
        self.assertEqual(pair["predecessor"],"missing")
        self.assertAlmostEqual(d.features(pair)["aperture_delta_mm"],9.3)
        trace[-1][2:4]=[900.,900.]
        self.assertEqual(pair,d.first_pair(trace,keep,noise,gap,51))
        self.assertEqual(pair,d.first_pair(trace,keep,noise,gap,100))

    def test_two_consecutive_and_clipped_noise(self):
        trace=[[i,"place",2.,.01,0.,10.] for i in (1,11,21)]
        keep=[True]*3;noise=np.array([[.9,-1.],[0.,0.],[.9,-1.]])
        self.assertIsNone(d.first_pair(trace,keep,noise,np.zeros(3),100))
        noise[1]=[.01,-1.]
        pair=d.first_pair(trace,keep,noise,np.zeros(3),100)
        self.assertEqual(pair["second"]["force_N"],[2.01,0.])
        self.assertEqual(pair["usable"],32)
        self.assertTrue(d.accepts(pair,d.FIXED))
        self.assertFalse(d.accepts(pair,"min_0.5"))

    def test_selection_requires_challenge_and_protects_failures(self):
        def x(group,force,delta):
            pair=dict(first=dict(force_N=[3.,1.],opening_mm=10),
                      second=dict(force_N=force,opening_mm=10+delta))
            return dict(args=["dev","cylinder",40,40,1,145],group=group,pair=pair,lead_ms=80)
        failed=x("failed",[2.2,1.9],-.5); released=x("released",[20.,.02],1.)
        self.assertEqual(d.selection([failed])["selected"],"baseline")
        sel=d.selection([failed,released])
        self.assertTrue(sel["challenge_covered"])
        self.assertNotEqual(sel["selected"],"baseline")
        self.assertTrue(d.accepts(failed["pair"],sel["selected"]))
        self.assertFalse(d.accepts(released["pair"],sel["selected"]))

    def test_cohort_disjoint(self):
        self.assertEqual(len(d.jobs("dev")),96)
        self.assertEqual(len(d.jobs("holdout")),480)
        self.assertTrue(set(d.SEEDS["dev"]).isdisjoint(d.SEEDS["holdout"]))
        self.assertFalse(set(d.SIZES["dev"]) & set(d.SIZES["holdout"]))

    def test_archive_and_freeze(self):
        root=d.ROOT
        chosen=d.load_frozen(root/"FROZEN.json")
        for split in d.SIZES:
            with self.subTest(split=split):
                cases=d.load(root/split,split)
                if split=="dev":
                    self.assertEqual(d.selection(cases),json.loads((root/split/"selection.json").read_text()))
                    self.assertEqual(d.selection(cases)["selected"],chosen)
                expected=d.summarize(cases,chosen,list(d.SEEDS[split]))
                self.assertEqual(expected,json.loads((root/split/"summary.json").read_text()))
