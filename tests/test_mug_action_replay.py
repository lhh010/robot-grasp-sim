import unittest

import numpy as np

from robot_grasp.so101 import mug_action_replay as r


class MugActionReplayTests(unittest.TestCase):
    def test_single_and_grouped_swaps_do_not_modify_input(self):
        a=np.array([.2,-.3,.7,-.15])
        for key,ids in dict(yaw=[0],height=[1],nominal=[2],slip=[3],
                            effort=[2,3],geometry=[0,1]).items():
            expected=a.copy()
            expected[ids]=0
            x,fb=r.swaps(a)["swap_"+key]
            np.testing.assert_array_equal(x,expected)
            self.assertTrue(fb)
        np.testing.assert_array_equal(a,[.2,-.3,.7,-.15])

    def test_frozen_splits_are_new(self):
        self.assertEqual(len(r.TEST),12)
        self.assertTrue(set(r.DEV).isdisjoint(r.TEST))
        self.assertTrue(set(r.TEST).isdisjoint(range(5590100,5590112)))
        self.assertTrue(set(r.TEST).isdisjoint(range(5591000,5591024)))

    def test_measure_observer_keeps_exact_stock_score(self):
        seed=r.DEV[0]
        trace=r.TraceContinuous(r.ct.TARGET,"mug")
        original=r.ct.ContinuousTrial(r.ct.TARGET,"mug")
        for trial in (trace,original):
            trial.reset(seed,True)
            trial.evaluate(np.zeros(4))
        self.assertEqual(trace.score,original.score)
        self.assertEqual("damage" in trace.events, trace.score["reason"]=="damage")
        self.assertEqual("collision" in trace.events, trace.score["collision"])
        trace.reset(seed,True)
        self.assertEqual(trace.events,{})

    def test_v020_replayed_without_continuous_feedback(self):
        rule=r.TraceTrial(r.ct.TARGET,"mug")
        replay=r.TraceContinuous(r.ct.TARGET,"mug")
        rule.reset(r.DEV[1],True)
        list(rule.run(r.RULE))
        replay.reset(r.DEV[1],True)
        replay.evaluate(r.ct.DEFAULT,feedback=False)
        self.assertEqual({k:replay.score[k] for k in rule.score},rule.score)
        self.assertEqual(replay.events,rule.events)


if __name__=="__main__":
    unittest.main()
