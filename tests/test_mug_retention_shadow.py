import unittest

from robot_grasp.so101.mug_retention_shadow import (
    DEV, HOLDOUT, HEIGHTS, classify, episode, features, first_warning, freeze, leads_ms,
)


class ShadowWarnings(unittest.TestCase):
    def test_causal_threshold_uses_only_past_window(self):
        a = [(20-i*.1, [.44,.42], 10.) for i in range(5)]
        gap, tactile = features(a)
        self.assertAlmostEqual(gap,.4)
        self.assertAlmostEqual(tactile,.5)
        prefix=[(1.,gap,tactile),(1.02,.1,.2)]
        self.assertEqual(first_warning(prefix,0,.3),1.)
        self.assertIsNone(first_warning(prefix,1,1.))
        self.assertEqual(first_warning(prefix+[(1.04,0.,1.1)],0,.3),1.)
        with self.assertRaises(ValueError):
            features(a[:4])

    def test_threshold_never_trained_on_holdout_split(self):
        self.assertTrue(set(HOLDOUT).isdisjoint(DEV))
        rows=[dict(eligible=True,upright=True,scores=[(1.,.12,.4)],loss_s=None)]*9
        rows += [dict(eligible=True,upright=False,scores=[(1.,.3,.6)],loss_s=1.1)]
        self.assertEqual(freeze(rows), {"gap":.25,"tactile":.6})
        self.assertEqual(leads_ms(rows[-1],1.),100)
        self.assertLess(leads_ms(rows[-1],1.12),0)

    def test_shadow_replay_retains_body_and_rim_outcome(self):
        rows=episode(5020100)
        self.assertEqual(tuple(r["target_mm"] for r in rows),HEIGHTS)
        self.assertTrue(rows[0]["upright"])
        self.assertFalse(rows[-1]["upright"])
        self.assertTrue(rows[-1]["eligible"])
        self.assertTrue(rows[-1]["strict_rim"])
        out=classify(rows,{"gap":.25,"tactile":.6})
        self.assertIsNone(out[0]["alert_s"]["reject_42"])
        self.assertEqual(out[-1]["alert_s"]["reject_42"],rows[-1]["carry_start_s"])


if __name__ == "__main__":
    unittest.main()
