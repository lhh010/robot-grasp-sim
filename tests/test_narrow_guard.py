import unittest
from robot_grasp.so101 import narrow_guard as n


class NarrowTests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(set(n.jobs("holdout"))),108)
        self.assertFalse(set(n.SEEDS["holdout"]) & set(n.g.SEEDS["holdout"]))

    def test_trigger_accounting(self):
        def arm(hit):
            return dict(jaw=hit,other=False,place=True,alarm=True,stop=False,success=False,
                        strict=False,safe=not hit,collision=hit,high=False,released=True,
                        withdrawal="ik")
        x=dict(args=n.jobs("holdout")[0],guard=arm(False),early_slow=arm(True),trigger=True)
        z=n.detail([x])
        self.assertEqual(z["jaw_delta"]["removed"],[x["args"]])
        self.assertEqual(z["safe_delta"]["added"],[x["args"]])
        self.assertFalse(z["false_stops"])
        self.assertEqual(z["guard"]["success"],0)

    def test_unpaired(self):
        result=n.detail([dict(args=n.jobs("dev")[0])])
        self.assertEqual(result["paired"],0)
        self.assertEqual(result["n"],1)
