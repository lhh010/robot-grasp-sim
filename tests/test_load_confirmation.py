import unittest

from robot_grasp.so101 import load_confirmation as c


class ConfirmationTests(unittest.TestCase):
    def test_sources(self):
        for a in (False,True,None):
            for b in (False,True,None):
                value = c.confirm(a,b)
                self.assertIs(value, None if None in (a,b) else a and b)

    def test_design(self):
        self.assertEqual(len(set(c.jobs("dev"))),48)
        self.assertEqual(len(set(c.jobs("holdout"))),240)
        self.assertTrue(set(c.SEEDS["dev"]).isdisjoint(c.SEEDS["holdout"]))
        self.assertTrue(set(c.OBJECTS["dev"]).isdisjoint(c.OBJECTS["holdout"]))

    def test_gate(self):
        z = {s:dict(confirmed=dict(light=12,heavy_as_light=0,missing=0)) for s in c.SCENARIOS}
        for s in ("bad_table","bad_arm"):
            z[s]["confirmed"].update(light=0,missing=48)
        self.assertTrue(c.gate(48,dict(strict=48),z))
        for s in c.REQUIRED:
            z[s]["confirmed"]["heavy_as_light"]=1
            self.assertFalse(c.gate(48,dict(strict=48),z))
            z[s]["confirmed"]["heavy_as_light"]=0
        z["stress"]["confirmed"]["light"]=0
        self.assertFalse(c.gate(48,dict(strict=48),z))

    def test_rejected_retained(self):
        z=c.evaluate(dict(args=c.jobs("dev")[0],gate="reject"),c.g.model())
        for s in c.SCENARIOS:
            self.assertIsNone(z[s]["confirmed"])
