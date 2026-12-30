import unittest
from copy import deepcopy

from robot_grasp.so101 import rigid_drive as d


class RigidTests(unittest.TestCase):
    def test_design(self):
        args = d.jobs("holdout")
        self.assertEqual(len(set(args)), 120)
        self.assertEqual(len({x[4] for x in args}), 12)
        self.assertEqual(len({x[1:4] for x in args}), 7)
        self.assertTrue(set(d.SEEDS["dev"]).isdisjoint(d.SEEDS["holdout"]))

    def test_missing_lane_and_rejection(self):
        args = d.jobs("dev")[0]
        row = dict(args=args, decision=dict(status="reject", candidate=None), results={})
        self.assertEqual(d.case(row, args)["status"], "reject")
        row["decision"]["status"] = "candidate"
        with self.assertRaisesRegex(ValueError, "missing arm"):
            d.case(row, args)

    def test_drive_and_prefix(self):
        base = dict(before="abc", telemetry=dict(trace=[[100, "close"]]), guard=dict(enabled=True),
                    intervention=dict(planned=dict(close=100, carry=500, place=1650), rule="r"),
                    drive100=[[.85, .85]]*50)
        run = deepcopy(base)
        with self.assertRaisesRegex(ValueError, "lift drive"):
            d.verify(run, base, "drive90")
        run["drive100"] = [[.90, .90]]*50
        d.verify(run, base, "drive90")
        run["telemetry"]["trace"][0].append(1.)
        with self.assertRaisesRegex(ValueError, "different close"):
            d.verify(run, base, "drive90")

    def test_reject_missing_sample(self):
        with self.assertRaises(ValueError):
            d.analyze([], d.jobs("holdout"))
