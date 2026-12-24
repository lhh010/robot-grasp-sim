import unittest
from robot_grasp.so101 import visibility_spatial as s


class VisibilitySpatialTests(unittest.TestCase):
    def test_frozen_manifest(self):
        self.assertEqual(s.THRESHOLD,.02)
        self.assertEqual(len(s.MANIFEST),10)
        self.assertEqual(s.MANIFEST["44_shift8"][2],(8,-8))
        self.assertFalse(set(sum(s.SEEDS.values(),()))&set(sum(s.vis.SEEDS.values(),())))
        with self.assertRaises(ValueError):s.summary([],"dev")

    def row(self,clean="box",old="false_empty",new="unknown"):
        return {"missing_cup":False,"truth":{},"modes":{
            "clean":{"fused":{"label":clean}},
            "28_both":{"fused":{"label":old},"guard":{"label":new}}}}

    def test_outcome_distinction(self):
        r=s.count_mode(self.row(),"28_both");self.assertEqual(r["blocked"],1);self.assertEqual(r["residual"],0)
        r=s.count_mode(self.row(old="false_empty",new="false_empty"),"28_both");self.assertEqual(r["residual"],1)
        r=s.count_mode(self.row(old="unknown",new="unknown"),"28_both");self.assertEqual(r["base_false_empty"],0)
        r=s.count_mode(self.row(old="underfit",new="underfit"),"28_both");self.assertEqual(r["new_underfit"],1)
        self.assertEqual(r["nonempty_changed"],0)

    def test_guard_nonempty_fit_exact(self):
        original=("box",object())
        self.assertIs(s.vis.guard(original,{"score":.9},s.THRESHOLD),original)
