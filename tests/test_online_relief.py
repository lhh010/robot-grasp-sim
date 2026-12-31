import unittest

from robot_grasp.so101 import online_relief as r


def paired(m):
    fixed = dict(success=True,strict=True,collision=False,alarm=False,high=False,released=True,
                 peak=1.4,impulse=10.)
    return dict(args=["dev","box",36,43,9341000,m,1.],changed=m==135,
                fixed=fixed,adaptive=dict(fixed,impulse=9.6 if m==135 else 10.))


class TestRelief(unittest.TestCase):
    def test_forbidden_inputs(self):
        obs = dict(args=["dev","box",36,43,9341000,None,None],plan={"close":10,"approach":10},
                   trace=[[132]],vertical=[[0,0]],scale=[120])
        with self.assertRaises(ValueError):
            r.decision(obs)
        obs["args"][-2] = 135
        obs["trace"] = [[131]]
        with self.assertRaises(ValueError):
            r.decision(obs)

    def test_threshold(self):
        z = r.group([paired(135),paired(155)])
        self.assertTrue(r.gate(z))
        self.assertAlmostEqual(z["delta"],-2.)
        for change in (dict(heavy_steps=1),dict(interval=[-2.,0.]),dict(delta=-.9),
                       dict(light_steps=0),dict(adaptive=dict(z["adaptive"],collision=1))):
            self.assertFalse(r.gate(dict(z,**change)))

    def test_regression_and_reject(self):
        a = paired(135)
        a["adaptive"]["strict"] = False
        rejected = r.check(dict(meta={"gate":"reject"},args=a["args"]))
        z = r.group([a,rejected])
        self.assertEqual((z["n"],z["regressed"],z["common"]),(2,1,0))
        self.assertFalse(r.gate(z))

    def test_check_prefix(self):
        with self.assertRaisesRegex(ValueError,"physics"):
            r.check(dict(args=[],meta={"gate":"admitted"},fixed={"prefix":"a"},adaptive={"prefix":"b"}))

    def test_cohort(self):
        self.assertEqual(len(set(r.jobs("dev"))),48)
        self.assertEqual(len(set(r.jobs("holdout"))),240)
        self.assertFalse(set(r.SEEDS["holdout"]) & set(r.a.SEEDS["holdout"]))
        with self.assertRaises(ValueError):
            r.analyze([], "dev")
