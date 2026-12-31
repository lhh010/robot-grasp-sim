import unittest
from unittest.mock import patch
import lzma
import json

import numpy as np

from robot_grasp.so101 import dual_confirmation as d


class DualConfirmationTests(unittest.TestCase):
    def test_truth_table(self):
        expected={
            (True,True):(True,"both_light"),(False,False):(False,"both_not_light"),
            (True,False):(False,"scale_only_light"),(False,True):(False,"lift_only_light"),
            (None,True):(None,"scale_missing"),(None,False):(None,"scale_missing"),
            (True,None):(None,"lift_missing"),(False,None):(None,"lift_missing"),
            (None,None):(None,"both_missing")}
        for (s,l),v in expected.items():
            self.assertEqual(d.confirm(s,l),v)

    def test_both_can_be_indistinguishable(self):
        self.assertEqual(d.confirm(True,True),(True,"both_light"))

    def test_fault_only_after_reference(self):
        jac=np.asarray([.3,.2,0.,0.,0.])
        tau=np.ones(5)
        pads=np.asarray([.5,.5])
        samples={0:(1,"lower",tau,jac,0.,pads),1:(11,"lift",tau,jac,1.,pads)}
        mask=np.array([True,False])
        with patch.object(d.f,"source",return_value=(samples,mask)):
            changed,keep=d.lift_source({},"post20")
        self.assertIs(changed[0][2],tau)
        self.assertTrue(d.verify_fault(samples,changed,.02))
        self.assertTrue(np.array_equal(keep,mask))
        self.assertAlmostEqual(float(np.sum(pads-changed[1][5])),.02*10.81)

    def test_reference_fault_detection(self):
        jac=np.asarray([.3,.2,0.,0.,0.])
        tau=np.ones(5)
        pads=np.asarray([.5,.5])
        r={0:(1,"lower",tau,jac,0.,pads)}
        modified={0:(1,"lower",tau-.001,jac,0.,pads)}
        with self.assertRaises(ValueError):
            d.verify_fault(r,modified,.02)

    def test_gate_rejects_heavy_and_no_coverage(self):
        n=48
        physics=dict(strict=n,released=n,collision=0,high=0,alarm=0)
        totals={k:{"both":dict(light=12,heavy_as_light=0,missing=0)}
                for k in d.NORMAL+d.FAULT}
        totals.update({k:{"both":dict(light=0,heavy_as_light=0,missing=n)} for k in d.MISSING})
        self.assertTrue(d.decision_gate(n,physics,totals)[0])
        totals["both20"]["both"]["heavy_as_light"]=1
        self.assertFalse(d.decision_gate(n,physics,totals)[0])
        totals["both20"]["both"]["heavy_as_light"]=0
        totals["both20"]["both"]["light"]=0
        self.assertFalse(d.decision_gate(n,physics,totals)[0])

    def test_cohorts(self):
        dev,held=d.jobs("dev"),d.jobs("holdout")
        self.assertEqual((len(dev),len(held)),(48,240))
        self.assertFalse({x[1:4] for x in dev}&{x[1:4] for x in held})
        self.assertFalse({x[4] for x in dev}&{x[4] for x in held})
        self.assertFalse({x[4] for x in dev}&{x[4] for x in d.s.jobs("dev")+d.s.jobs("holdout")})

    def test_archive(self):
        out=d.ROOT/"dev"
        if not (out/"cases.json.xz").exists():
            self.skipTest("new archive not collected")
        rows=[x for p in sorted(out.glob("[0-9][0-9][0-9].xz"))
              for x in json.loads(lzma.decompress(p.read_bytes()))]
        result=d.analyze(rows,"dev")
        self.assertEqual(result,json.loads(lzma.decompress((out/"cases.json.xz").read_bytes())))
        self.assertEqual({k:v for k,v in result.items() if k!="cases"},json.loads((out/"summary.json").read_bytes()))
        for scenario,entries in result["totals"].items():
            self.assertLessEqual(entries["both"]["light"],min(entries["scale"]["light"],entries["learned"]["light"]))
            self.assertLessEqual(entries["both"]["heavy_as_light"],min(entries["scale"]["heavy_as_light"],entries["learned"]["heavy_as_light"]))
            self.assertEqual(sum(entries["reasons"].values()),48)
        if not result["passed"]:
            self.assertFalse((d.ROOT/"holdout").exists())


if __name__=="__main__":
    unittest.main()
