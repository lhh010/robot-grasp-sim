import copy
import unittest

from robot_grasp.so101 import live_recovery as live


class LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = live.p.cal.load(live.ROOT/"dev/box")

    def test_time_and_decision_state(self):
        row = next(r for r in self.rows if r["case"]=="strips")
        record = live.verify_frames(row,"dev")
        self.assertEqual(record["wait_ms"],34)
        self.assertEqual(len(row["exposures"]),3)
        self.assertEqual(row["input"]["qpos"],row["exposures"][1]["qpos"])
        self.assertEqual(record["accepted"],dict(single=False,retry=False,fusion=True))

    def test_mismatch_thresholds(self):
        a = dict(xy_m=[0.,0.],requested_open_m=.04,yaw_deg=89.)
        self.assertTrue(live.divergence(a,None)["false_accept"])
        self.assertFalse(live.divergence(a,dict(a,yaw_deg=-89.))["false_accept"])
        for k,v in (("xy_m",[0.,.0011]),("yaw_deg",86.),("requested_open_m",.043)):
            self.assertTrue(live.divergence(a,dict(a,**{k:v}))["false_accept"])

    def test_reject_permanent(self):
        for row in self.rows:
            if row["case"]=="permanent":
                self.assertEqual(row["arms"]["so101"]["values"],{})
                self.assertFalse(live.verify_frames(row,"dev")["accepted"]["fusion"])

    def test_detect_invalid_time_and_handoff(self):
        source = next(r for r in self.rows if r["case"]=="transient")
        for k in ("step","qpos","masked_sha256"):
            row = copy.deepcopy(source)
            row["exposures"][1][k] = None
            with self.assertRaises(ValueError):
                live.verify_frames(row,"dev")

    def test_frozen_action_rechecked(self):
        row = copy.deepcopy(next(r for r in self.rows if r["case"]=="clean"))
        model = live.s.frozen()
        live.verify_runs(row,model)
        row["arms"]["so101"]["values"][row["physics"]][1]["high_steps"] = 777
        with self.assertRaises(ValueError):
            live.verify_runs(row,model)

    def test_split_and_balance(self):
        for table in (live.SEEDS,live.DIMS):
            self.assertTrue(set(table["dev"]).isdisjoint(table["holdout"]))
        labels = [live.CASES[(i+j)%5] for i in range(5) for j in range(12)]
        self.assertEqual([labels.count(case) for case in live.CASES],[12]*5)
