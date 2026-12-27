import json
from pathlib import Path
import unittest
import numpy as np
from robot_grasp.so101 import edge_independent as a


class EdgeIndependentTests(unittest.TestCase):
    def test_projected_width_tolerance_keeps_decisions_exact(self):
        x=dict(raw_span_m=.05,width_pass=True,yaw_deg=10.)
        self.assertTrue(a.same_plan_fields(x,dict(x,raw_span_m=.05+1e-16),a.SPAN_FIELDS))
        for patch in (dict(width_pass=False),dict(yaw_deg=10.+1e-14),
                      dict(raw_span_m=.051),dict(raw_span_m=float("nan"))):
            self.assertFalse(a.same_plan_fields(x,dict(x,**patch),a.SPAN_FIELDS))

    def test_disjoint_design(self):
        self.assertFalse(set(a.DIMS["dev"]) & set(a.DIMS["holdout"]))
        self.assertFalse(set(a.SEEDS["dev"]) & set(a.SEEDS["holdout"]))

    def test_edge_only_after_exhaustion(self):
        d=np.full((320,320),.26,dtype="<f4")
        d[110:210,110:210]=.22
        strict,edge=a.observe_plan([d,d,d])
        self.assertIs(strict,edge)
        self.assertEqual(strict["frame"],0)
        self.assertIsNotNone(strict["candidate"])

    def test_permanent_strip_reject(self):
        d=np.full((320,320),.26,dtype="<f4")
        d[110:210,110:210]=.22
        d[:,136:184]=0
        strict,edge=a.observe_plan([d,d,d])
        self.assertIsNone(strict["candidate"])
        self.assertIsNone(edge["candidate"])
        self.assertEqual(edge["frame"],2)

    def test_hidden_motion_is_not_safe_completeness(self):
        old=np.full((320,320),.26,dtype="<f4")
        old[120:200,120:200]=.22
        new=np.full_like(old,.26)
        new[120:200,124:204]=.22
        ma,mb=a.stress_masks(old,new,"hidden_xy2_four")
        f=np.where(ma,old,0).astype("<f4")
        g=np.where(mb,new,0).astype("<f4")
        strict,edge=a.observe_plan([f,g,g])
        self.assertIsNone(strict["candidate"])
        self.assertIsNotNone(edge["candidate"])
        evidence=a.describe_plan(edge,[f,g,g],[old,new,new])
        self.assertGreater(evidence["freshness"]["stale_foreground"],0)
        self.assertEqual(evidence["freshness"]["visible_changed_rays"],4)
        self.assertTrue(evidence["error"]["false_accept"])

    def test_archives(self):
        root=Path("experiments/edge_independent")
        for split in a.DIMS:
            if not (root/split/"summary.json").exists():
                self.skipTest("collection pending")
            self.assertEqual(a.summarize(root/split,split),json.loads((root/split/"summary.json").read_text()))
