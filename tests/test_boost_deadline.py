"""Causal timing, packet-prefix and paired-selection checks."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from robot_grasp.so101 import boost_deadline as d


class DeadlineTests(unittest.TestCase):
    def test_cohorts(self):
        a,b=d.DIMS.values()
        self.assertFalse(set(a)&set(b))
        self.assertFalse(set(d.SEEDS["dev"])&set(d.SEEDS["holdout"]))
        self.assertEqual(len(b)*len(d.SEEDS["holdout"]),60)

    def test_channel_prefix(self):
        samples=np.arange(1,10,dtype=float)/10
        ch=d.realization(np.random.default_rng(9))
        early=d.received(samples[:3],ch,50)
        later=d.received(samples[:5],ch,70)
        latest=d.received(samples[:7],ch,90)
        self.assertEqual(early,later[:3])
        self.assertEqual(later,latest[:5])
        with self.assertRaises(ValueError):
            d.received(samples[:2],ch,50)

    def test_shared_offset_and_mask(self):
        ch=(-.2,np.array([.1]*7),np.array([True,False,True,True,True,False,True]))
        packets=d.received([.0,.7,.8,.9,1.,1.1,1.2],ch,90)
        self.assertEqual([v is None for v in packets],[False,True,False,False,False,True,False])
        np.testing.assert_allclose([x for x in packets if x is not None],[0,.7,.8,.9,1.1])

    def test_policy_only_new_available_information(self):
        ch=(0.,np.zeros(7),np.ones(7,dtype=bool))
        samples=[.6,.6,.6,1.1,1.1,1.1,1.1]
        self.assertEqual(d.decision_record("binary100",90,samples,ch)[0],0)
        self.assertEqual(d.decision_record("late_old",90,samples,ch)[0],0)
        self.assertEqual(d.decision_record("late_extended",90,samples,ch)[0],3)
        i,trace=d.decision_record("sequential",90,samples,ch)
        self.assertEqual(i,3)
        self.assertEqual(trace[0]["packets"],trace[1]["packets"][:3])
        self.assertIsNone(trace[0]["boost"])
        self.assertTrue(trace[1]["boost"])

    def test_empty_high_and_early_never_undone(self):
        missing=(0.,np.zeros(7),np.zeros(7,dtype=bool))
        self.assertEqual(d.decision_record("sequential",90,[.1]*7,missing)[0],1)
        valid=(0.,np.zeros(7),np.ones(7,dtype=bool))
        i,trace=d.decision_record("sequential",90,[.9]*3+[.2]*4,valid)
        self.assertEqual(i,1)
        self.assertEqual(len(trace),1)
        sparse=(0.,np.zeros(7),np.array([True,False,False,False,False,False,True]))
        i,trace=d.decision_record("sequential",90,[.2]*7,sparse)
        self.assertEqual(i,3)

    def test_regressions_not_netted(self):
        a=dict(strict=True,clean=True,**dict.fromkeys(d.HAZARDS,False))
        bad=dict(a,strict=False,clean=False,collision=True)
        g=[a,a,bad,a]
        c=d.regression(g,2)
        self.assertFalse(d.admissible(c))
        self.assertEqual(c["strict_removed"],1)
        self.assertTrue(d.admissible(d.regression(g,3)))

    def test_freeze_uses_dev_only(self):
        f=dict(strict=True,clean=True,**dict.fromkeys(d.HAZARDS,False))
        bad=dict(f,strict=False,clean=False,collision=True)
        with patch.object(d,"validate"),patch.object(d,"groups",return_value=[(None,None,[f,f,f,bad])]),patch.object(d,"metrics",side_effect=lambda x:x):
            out=d.freeze([])
        self.assertEqual(out["late"],70)

    def test_archive_if_present(self):
        root=Path("experiments/so101_boost_deadline")
        if not (root/"holdout/summary.json").exists():
            self.skipTest("archive not yet collected")
        dev=d.p.cal.load(root/"dev")
        frozen=d.freeze(dev)
        self.assertEqual(frozen,json.loads((root/"dev/frozen.json").read_text()))
        for split,rows in [("dev",dev),("holdout",d.p.cal.load(root/"holdout"))]:
            result=d.summarize(rows,split,frozen)
            self.assertEqual(result,json.loads((root/split/"summary.json").read_text()))


if __name__=="__main__":
    unittest.main()
