import unittest
from robot_grasp.so101 import contact_closure as a


def packet(source, opening=7., high=.2):
    return dict(source=source, usable=source+21, opening_mm=opening, force_N=[0.,high])


class ContactClosureTests(unittest.TestCase):
    def test_confirmation_timestamp_and_gap(self):
        hits = a.first_hits([packet(1),packet(21)],10.)
        self.assertEqual(hits,dict(closure=22,low=22,joint=22,confirm=42))
        self.assertIsNone(a.first_hits([packet(1),packet(31)],10.)["confirm"])

    def test_nonqualifying_resets(self):
        for p in (packet(11,7.01),packet(11,high=.25)):
            hits = a.first_hits([packet(1),p,packet(21)],10.)
            self.assertIsNone(hits["confirm"])

    def test_missing_reference_keeps_force(self):
        self.assertEqual(a.first_hits([packet(1),packet(11)],None),
                         dict(closure=None,low=22,joint=None,confirm=None))

    def test_gain_and_stock_abort(self):
        x = dict(group="failed",lanes={"0":dict(base=100,closure=160)})
        self.assertTrue(a.metric(x,"0","closure"))
        x["lanes"]["0"]["base"] = 101
        self.assertFalse(a.metric(x,"0","closure"))
        x.update(group="alarm",abort_lead=160)
        self.assertFalse(a.metric(x,"0","closure"))
        x["abort_lead"] = 158
        self.assertTrue(a.metric(x,"0","closure"))

    def test_pairs(self):
        self.assertEqual(len(set(a.jobs("holdout"))),288)
        self.assertFalse(set(a.SEEDS["holdout"]) & set(a.SEEDS["dev"]))
        self.assertFalse(set(a.SEEDS["holdout"]) & set(a.c.SEEDS["holdout"]))
