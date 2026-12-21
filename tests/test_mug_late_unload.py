import unittest

from robot_grasp.so101 import mug_late_unload as m


class LateUnloadTests(unittest.TestCase):
    def test_action_pair_only_differs_during_late_place(self):
        s=5611000 # archived development control; not in the new benchmark
        a=m.evaluate(("check","mug",(s,),*m.w.r.inputs()))
        seq={r["mode"]:r for r in a}
        for base,alt in (("hold44","late44"),("hold46","late46")):
            p,q=seq[base],seq[alt]
            self.assertEqual(p["action"],q["action"])
            self.assertEqual(p["activation"]["step"],500)
            self.assertEqual(p["activation"]["prefix"],q["activation"]["prefix"])
            self.assertEqual(p["activation"]["t"],q["activation"]["t"])
            self.assertAlmostEqual(p["activation"]["nominal_N"]-q["activation"]["nominal_N"],.02)

    def test_phase_starts_on_feedback_tick(self):
        self.assertEqual(m.START%10,0)
        self.assertAlmostEqual(1.15-m.START*.002,.15)
        self.assertTrue(set(m.DEV).isdisjoint(m.TEST))


if __name__=="__main__":
    unittest.main()
