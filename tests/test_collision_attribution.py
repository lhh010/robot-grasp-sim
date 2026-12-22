import unittest
from types import SimpleNamespace
from robot_grasp.so101 import collision_attribution as audit


class ContactAuditTests(unittest.TestCase):
    def test_exact_legacy_rules(self):
        m=SimpleNamespace(geom_bodyid=[0,1,2,3,4,5],body_weldid=[0,1,1,3,4,5])
        parts={3}; fingers=(4,5)
        f=lambda a,b:audit.legacy_pair(m,parts,fingers,a,b)
        self.assertFalse(f(1,2))
        self.assertFalse(f(0,3))
        self.assertFalse(f(3,4))
        self.assertTrue(f(3,1))
        self.assertTrue(f(4,5))
        self.assertTrue(f(0,4))
        for a in range(6):
            for b in range(6):
                if a!=b:
                    self.assertEqual(f(a,b),f(b,a))

    def test_distinguish_force_and_activity(self):
        pts=[dict(efc=-1,normal_N=None),dict(efc=0,normal_N=0.),
             dict(efc=4,normal_N=.01),dict(efc=6,normal_N=.011)]
        s=audit.streams(pts)
        self.assertEqual(s["raw"],pts)
        self.assertEqual(s["active"],pts[1:])
        self.assertEqual(s["loaded"],pts[3:])

    def test_summary_requires_full_cohort(self):
        with self.assertRaises(ValueError):
            audit.summarize([],"replay")

    def test_replay_holdout_disjoint(self):
        a,b,c=map(set,audit.SEEDS.values())
        self.assertFalse(a&b or b&c or a&c)
        self.assertEqual(len(c),12)

if __name__=="__main__": unittest.main()
