import json
from pathlib import Path
import unittest

from robot_grasp.so101 import selective_confirmation as s

ARGS=("dev","box",36,37,6261000,145)

def sample(i,phase="place",force=(0.,0.),gap=40.):
    return [1+10*i,phase,*force,0.,gap,0.,0.,0.,0.,0.,False]

class SelectiveConfirmationTests(unittest.TestCase):
    def detector(self,variant="place_bilateral"):
        d=s.Detector(ARGS,variant)
        d.keep[:]=True;d.noise[:]=0;d.gap[:]=0
        return d

    def run_trace(self,d,trace):
        for i in range(len(trace)):
            d.update(trace[:i+1],0,500)
        return d

    def test_fresh_recovery_cancels(self):
        trace=[sample(i,force=(.1,.1) if i>=3 else (0.,0.)) for i in range(8)]
        d=self.run_trace(self.detector(),trace)
        self.assertIsNone(d.first)
        e=d.events[0]
        self.assertEqual(e["candidate"]["step"],41)
        self.assertEqual(e["resolution"],"cancel_recovery")
        self.assertEqual(e["step"],51)
        self.assertEqual(e["packet"]["source_step"],31)

    def test_timeout_missing_is_not_recovery(self):
        trace=[sample(i,force=(.1,.1) if i>=3 else (0.,0.)) for i in range(8)]
        d=self.detector();d.keep[3:5]=False
        self.run_trace(d,trace)
        self.assertEqual(d.first["step"],61)
        self.assertEqual(d.first["candidate_step"],41)
        self.assertEqual(d.events[0]["resolution"],"timeout")

    def test_urgent_gap_and_boundary(self):
        d=self.detector()
        self.run_trace(d,[sample(i,"carry") for i in range(7)])
        self.assertEqual(d.first["step"],41)
        self.assertEqual(d.events[0]["resolution"],"immediate")
        d=self.detector();d.ref=44.;d.frozen=1
        self.run_trace(d,[sample(i) for i in range(7)])
        self.assertEqual(d.first["step"],41)
        self.assertEqual(d.events[0]["resolution"],"immediate")
        d=self.detector("both_bilateral")
        self.run_trace(d,[sample(i,"carry" if i<5 else "place") for i in range(7)])
        self.assertEqual(d.first["step"],51)
        self.assertEqual(d.events[0]["resolution"],"boundary_or_gap")

    def test_asymmetric_evidence_not_unilateral_only(self):
        for val,reason in [((0.,.2),"timeout"),((.04,.2),"cancel_recovery")]:
            trace=[sample(i,force=val if i>=3 else (0.,0.)) for i in range(8)]
            d=self.run_trace(self.detector("place_asymmetric"),trace)
            self.assertEqual(d.events[0]["resolution"],reason)

    def test_archive(self):
        root=Path("experiments/selective_confirmation")
        if not (root/"holdout/summary.json").exists():self.skipTest("archive not complete")
        rows=s.load(root/"dev_shadow","dev")
        self.assertEqual(s.dev_select(rows),json.loads((root/"dev_shadow/selection.json").read_bytes()))
        for split in ("dev","holdout"):
            rows=s.load(root/split,split)
            self.assertEqual(s.summarize(rows),json.loads((root/split/"summary.json").read_bytes()))

if __name__=="__main__":unittest.main()
