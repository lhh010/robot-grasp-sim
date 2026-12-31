import unittest

from robot_grasp.so101 import joint_redundancy as r


class RedundancyTests(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(len(set(r.jobs("dev"))),48)
        self.assertEqual(len(set(r.jobs("holdout"))),240)
        self.assertTrue(set(r.SEEDS["dev"]).isdisjoint(r.SEEDS["holdout"]))
        self.assertTrue(set(r.OBJECTS["dev"]).isdisjoint(r.OBJECTS["holdout"]))

    def test_causal_recovery_and_payload(self):
        samples = dict(enumerate("abcd"))
        keep = [False,False,True,True]
        self.assertEqual(r.recover(samples,keep,3,40)[0],[])
        data, arrivals, sent = r.recover(samples,keep,3,41)
        self.assertEqual(data,list("abc"))
        self.assertEqual(arrivals,{0:42,1:42,2:42})
        self.assertEqual(sent,9)
        data, arrivals, sent = r.recover(samples,keep,3,51)
        self.assertEqual(data,list("abcd"))
        self.assertEqual(arrivals[2],42)
        self.assertEqual(arrivals[3],52)

    def test_expiry_and_sensor_loss(self):
        data, _, _ = r.recover({0:1,1:2,3:4},[False]*3+[True],3,51)
        self.assertEqual(data,[2,4])
        self.assertEqual(r.recover({0:1},[False,True],1,51)[0],[])

    def test_replay_matches_single(self):
        row = dict(args=r.jobs("dev")[0],plan=dict(lower=500,close=700,lift=1275),
                   trace=[[i,"lower" if i<501 else "lift",[],[],0.,[0.]*5,[0.]*5,[1.]*5]
                          for i in range(1,901,10)],
                   abort=None,early_open=None,gate="admitted")
        for stream in r.STREAMS:
            scores = r.evaluate(row,stream)
            if stream in ("missing","contaminated"):
                self.assertIsNone(scores["6"]["240"]["upper"])
