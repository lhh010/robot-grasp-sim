import json
from pathlib import Path
import unittest
from robot_grasp.so101 import withdrawal_admission_audit as a

class AdmissionAuditTests(unittest.TestCase):
    def test_mask_and_original_priority(self):
        pkt=dict(force=[.04,.055],gap_mm=58)
        def make(**kw):
            args=dict(elapsed=100,history=21,net_speed=.025,speed=.25,opening=.06,budget=400,packets=[pkt,pkt]);args.update(kw)
            return a.mask(**args)
        self.assertEqual(make(),a.ALL)
        self.assertEqual(a.decision(make()),"plan")
        self.assertEqual(a.decision(make(budget=399,packets=[])),"time_budget")
        self.assertIsNone(a.decision(make(budget=399,opening=.0599)))
        self.assertIsNone(a.decision(make(packets=[pkt])))
        self.assertIsNone(a.decision(make(net_speed=.02501)))
        self.assertIsNone(a.decision(make(speed=.25001)))
        self.assertIsNone(a.decision(make(elapsed=99)))
        self.assertEqual(make(packets=[pkt]),a.PHYSICAL|a.BUDGET)
        self.assertIsNone(a.decision(make(packets=[pkt,dict(force=[0,.056],gap_mm=58)])))
        self.assertIsNone(a.decision(make(packets=[pkt,dict(force=[0,0],gap_mm=57.99)])))

    def test_gate_intersections_and_cutoff(self):
        intervals=[]
        for step,bits in enumerate([a.ALL^16,a.ALL^16,a.ALL^448,a.ALL,a.ALL^32],1):
            a.extend(intervals,step,bits)
        self.assertEqual(intervals[0],[1,2,a.ALL^16])
        s=a.interval_summary(intervals)
        self.assertEqual(s["within_budget"]["only_missing_opening"],2)
        self.assertEqual(s["within_budget"]["only_missing_packets"],1)
        self.assertEqual(s["within_budget"]["physical_and_packets"],1)
        self.assertEqual(s["within_budget"]["first_full_step"],4)
        self.assertEqual(s["late"]["first_full_step"],5)
        self.assertEqual(a.decision(intervals[-1][2]),"time_budget")

    def test_release_distinction(self):
        self.assertFalse(a.f.p.pick.separated(.001,0))
        self.assertFalse(a.f.p.pick.separated(.050,.01))
        self.assertTrue(a.f.p.pick.separated(.00101,.009))

    def test_clean_reject_retained(self):
        row=dict(args=["holdout","box",58,59,6290103,145],
                 status="clean_observation_reject",runs=[],
                 observation_reject=dict(reason="missing_proposal",frame=0))
        a.verify(row)
        d=a.describe([row])
        self.assertEqual(d["n"],1)
        self.assertEqual(d["counts"]["reject"],1)
        self.assertEqual(d["counts"]["observation_reject_missing_proposal"],1)
        self.assertEqual(d["status"]["clean_observation_reject"],1)

    def test_archive(self):
        root=Path("experiments/withdrawal_admission_audit")
        if not (root/"holdout/summary.json").exists():self.skipTest("archive pending")
        for split in ("dev","holdout"):
            rows=a.load(root/split,split)
            summary,cases=a.summarize(rows)
            self.assertEqual(a.c.canonical(summary),a.c.canonical(json.loads((root/split/"summary.json").read_bytes())))
            self.assertEqual(a.c.canonical(cases),a.c.canonical(json.loads((root/split/"cases.json").read_bytes())))

if __name__=="__main__":unittest.main()
