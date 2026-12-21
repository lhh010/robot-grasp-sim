import json
import unittest

import numpy as np

from robot_grasp.so101 import fixture_budget as fb


class FixtureBudgetTests(unittest.TestCase):
    def test_fixed_budget_and_matched_anchors(self):
        allseeds = set()
        for draw in fb.DRAWS:
            seqs = {d: set(fb.plan(d,draw)) for d in fb.DESIGNS}
            for seq in seqs.values():
                self.assertEqual(len(seq),30)
            self.assertEqual(len(seqs["repeated"] & seqs["coverage"]),26)
            self.assertEqual(len(seqs["repeated"] & seqs["mixed"]),26)
            self.assertEqual(len(seqs["repeated"] & seqs["mixed"] & seqs["coverage"]),26)
            for item in fb.TARGETS:
                self.assertEqual([len({s for i,s,_ in seqs[d] if i==item})
                                  for d in fb.DESIGNS],[2,2,3])
            seeds = {s for _,s,_ in set.union(*seqs.values())}
            self.assertFalse(allseeds & seeds)
            allseeds.update(seeds)
        self.assertFalse(allseeds & set(fb.TEST))
        self.assertEqual(len(fb.keys()),114)

    def test_fit_centers_by_item_then_omits_whole_fixture(self):
        contrasts = [dict(item=i,seed=j,heading=h,slope=2*h+b)
                     for i,b in [("bottle",10.),("mug",-20.)]
                     for j,h in enumerate((-.4,.3,.8))]
        self.assertAlmostEqual(fb.beta_fit(contrasts)["beta"],1.)
        self.assertAlmostEqual(fb.beta_fit(contrasts,1)["beta"],1.)
        self.assertAlmostEqual(fb.beta_fit(contrasts,2)["bounds"]["mug"][1],.3)
        self.assertEqual(fb.beta_fit(contrasts[:1])["beta"],0.)

    def test_archive_validation_and_json_safe_fits(self):
        rows = [dict(item=i,seed=s,action=a,robot=fb.ct.TARGET, start=[.39,-.12],
                     yaw=float(s%10),pose_error_m_deg=[0.,0.,0.],success=True,
                     collision=False,reason="",peak_N=.4,error_mm=0.)
                for i,s,a in fb.keys()]
        index = fb.checked_index(rows)
        with self.assertRaises(ValueError):
            fb.checked_index(rows + rows[-1:])
        with self.assertRaises(ValueError):
            fb.checked_index(rows[:-1])
        fit = fb.fit(index,np.zeros(62),"coverage",1)
        self.assertEqual(len(fit["local"]),46)
        self.assertEqual(len(fit["omit"]),4)
        self.assertEqual(len(fit["contrasts"]),12)
        self.assertEqual(fit["yaw"]["beta"],0.)
        self.assertEqual(fit,json.loads(json.dumps(fit)))


if __name__=="__main__":
    unittest.main()
