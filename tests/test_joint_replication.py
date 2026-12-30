import unittest

import numpy as np

from robot_grasp.so101 import joint_replication as r


def case(k, early, joint):
    return dict(args=["dev","box",38,39,k,135],group="failed",
                lanes={"0":dict(base=None,closure=early,joint=joint,confirm=None)})


class JointReplicationTests(unittest.TestCase):
    def test_prevent_net_cancellation(self):
        rows = [case(1,60,None),case(2,None,60)]
        x = r.paired(rows,"failed",["0"],[1,2],np.array([[0,1]]))["joint"]
        self.assertEqual(x["delta95"],[0,0])
        self.assertEqual(x["short_added"],[rows[0]["args"]])
        self.assertEqual(x["closure_only"],x["short_added"])
        self.assertEqual(x["candidate_only"],[rows[1]["args"]])

    def test_original_warning_is_retained(self):
        x = case(1,100,None)
        x["lanes"]["0"]["base"] = 60
        self.assertEqual(r.outcome(x,"joint",["0"]),(False,False))

    def test_missing_single_lane(self):
        x = case(1,100,100)
        x["lanes"]["160"] = dict(base=10,closure=100,joint=None)
        self.assertEqual(r.outcome(x,"joint",["0","160"]),(False,True))

    def test_cohort(self):
        self.assertEqual(len(set(r.jobs("holdout"))),240)
        for prior in (r.a,r.a.c):
            self.assertFalse(set(r.SEEDS["holdout"]) & set(prior.SEEDS["holdout"]))
