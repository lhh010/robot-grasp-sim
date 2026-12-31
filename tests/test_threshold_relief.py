import unittest

from robot_grasp.so101 import threshold_relief as t


def case(m,change):
    stats = dict(success=True,strict=True,released=True,high=False,alarm=False,collision=False,
                 peak=1.,impulse=10.)
    return dict(args=["dev","box",37,45,9351000,m,1.],fixed=stats,
                adaptive=dict(stats,impulse=9.6 if change else 10.),changed=change,
                decision=dict(light=change,arm=True,table=dict(light=change)))


class TestThreshold(unittest.TestCase):
    def test_middle_is_protected(self):
        rows = [case(m,m<145) for m in t.MASSES]
        z = t.summarize(rows)
        self.assertEqual((z["safe_side"],z["at_or_above"],z["arm"],z["table"]),(2,0,5,2))
        masses = {str(x["args"][-2]):t.summarize([x]) for x in rows}
        self.assertTrue(t.gate(z,masses))
        for mass in (145,150,155):
            self.assertFalse(t.gate(t.summarize(rows+[case(mass,True)]),masses))
        self.assertFalse(t.gate(z,dict(masses,**{"140":t.summarize([case(140,False)])})))

    def test_missing(self):
        z = t.summarize([dict(args=t.jobs("dev")[0],changed=False)])
        self.assertEqual((z["missing"],z["common"],z["safe_side"]),(1,0,0))

    def test_independent(self):
        self.assertEqual(len(set(t.jobs("dev"))),40)
        self.assertEqual(len(set(t.jobs("holdout"))),240)
        self.assertFalse(set(t.SEEDS["holdout"]) & set(t.r.SEEDS["holdout"]))
        with self.assertRaises(ValueError):
            t.analyze([], "dev")

    def test_surface_pairing(self):
        rows = [dict(args=x,meta=dict(gate="reject",frames=[x[-2]],path=None)) for x in t.jobs("dev")]
        self.assertEqual(t.analyze(rows,"dev")["shifts"]["frames"],4)
        rows[-1]["meta"]["path"] = "different"
        with self.assertRaises(ValueError):
            t.analyze(rows,"dev")
