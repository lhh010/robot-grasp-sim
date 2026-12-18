import json
import unittest

import numpy as np

from robot_grasp.robots.continuous_control import ContinuousTrial, DEFAULT, decode
from robot_grasp.robots.continuous_report import paired
from robot_grasp.robots.continuous_transfer import (OUT,SOURCE,SOURCE_SEEDS,SUPPORT_SEEDS,FRESH_SEEDS,
                                 TEST,TARGET,actions,context,fit,infer)
from robot_grasp.robots.robot_bench import Trial


class ContinuousTests(unittest.TestCase):
    def test_splits_and_action_bounds(self):
        self.assertNotIn(TARGET,SOURCE)
        sets = list(map(set,(SOURCE_SEEDS,SUPPORT_SEEDS,FRESH_SEEDS,TEST)))
        self.assertEqual(sum(map(len,sets)),len(set.union(*sets)))
        n = actions(TARGET,"cube",4250100)
        self.assertEqual(n.shape,(6,4))
        np.testing.assert_array_equal(n,actions(TARGET,"cube",4250100))
        self.assertTrue((abs(n)<=1).all())
        np.testing.assert_allclose(decode(DEFAULT),(0,.021,.435,0))
        for bad in ([0,1],[0,0,np.nan,0]):
            with self.assertRaises(ValueError):
                decode(bad)

    def test_exact_baseline_with_disabled_feedback(self):
        b = Trial(TARGET,"mug")
        v = ContinuousTrial(TARGET,"mug")
        b.reset(4300001,True)
        v.reset(4300001,True)
        list(b.run())
        out = v.evaluate(DEFAULT,feedback=False)
        self.assertEqual({k:out[k] for k in b.score},b.score)
        self.assertEqual(v.trace,[])

    def test_headless_viewer(self):
        if not (OUT/"actors.npz").exists():
            self.skipTest("no trained policy")
        from robot_grasp.robots.robot_view import Session
        s=Session(TARGET,"bottle",4350101,True,"adapt_15",True)
        s.play()
        while s.action:
            s.step()
        self.assertEqual(s.env.score["robot"],TARGET)
        self.assertEqual(s.env.score["seed"],4350101)
        self.assertIn("command",s.env.score)
        s.switch("ur5e","bottle")
        self.assertEqual(s.mode,"source_heldout")
        self.assertIn("rule",s.modes())

    def test_policy_rebuild_and_paired_counts(self):
        if not (OUT/"test.json").exists():
            self.skipTest("no stored evaluation")
        read = lambda name: json.loads((OUT/(name+".json")).read_text(encoding="utf-8"))
        source,support,rows = map(read,("source","support","test"))
        self.assertEqual(len(source),480)
        self.assertEqual(len(support),90)
        have = fit(source,support)
        with np.load(OUT/"actors.npz",allow_pickle=False) as want:
            for k in have:
                np.testing.assert_allclose(have[k],want[k],atol=1e-10)
        ctx = context(TARGET,"bottle",[.39,-.12],0.)
        for mode in ("zero","adapt_5","adapt_15","scratch_15"):
            a = infer(ctx,have,mode)
            self.assertEqual(a.shape,(4,))
            self.assertTrue((abs(a)<=1).all())
        def group(split,mode):
            return [r for r in rows if r["split"]==split and r["robot"]==TARGET and r["mode"]==mode]
        self.assertEqual(sum(r["success"] for r in group("legacy","v020_transfer")),34)
        for split in ("legacy","fresh"):
            for mode in ("zero","adapt_5","adapt_15","scratch_15","adapt_15_open_loop","adapt_15_no_slip"):
                r,base = group(split,mode),group(split,"v020_transfer")
                self.assertEqual(len(r),60)
                paired(r,base)

if __name__=="__main__":
    unittest.main()
