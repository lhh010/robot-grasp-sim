import unittest
from robot_grasp.so101 import table_scale as t


class TableScaleTests(unittest.TestCase):
    def test_standard(self):
        self.assertAlmostEqual(t.standard(),100.,delta=.1)

    def test_calibration(self):
        z = t.decide([(k,k+21,11+1.06*135) for k in range(210,701,10)],
                     [11,223,117],800)
        self.assertTrue(z["light"])
        self.assertAlmostEqual(z["estimate"],135.)
        self.assertGreater(z["raw"],145.)

    def test_clock_and_bounds(self):
        packets = [(k,k+21,141.) for k in range(210,401,10)]
        self.assertIsNone(t.decide(packets,[0,200,100],420)["light"])
        self.assertFalse(t.decide(packets,[0,200,100],421)["light"])
        self.assertIsNone(t.decide(packets,[0,200,110],421)["light"])
        self.assertIsNone(t.decide(packets,[0,220,100],421)["light"])

    def test_channel_excludes_mass_and_surface(self):
        cohort = t.jobs("dev")
        self.assertEqual(len(set(cohort)),48)
        self.assertEqual(len(set(t.jobs("holdout"))),240)
        self.assertTrue(set(t.OBJECTS["dev"]).isdisjoint(t.OBJECTS["holdout"]))
        def observations(args):
            return t.sample(dict(args=args,scale=[135.]*80),"stress")
        self.assertEqual(observations(cohort[0]), observations(cohort[3]))

    def test_gate_requires_coverage_and_fault_abstention(self):
        totals = {s:dict(light=12,heavy_as_light=0,missing=0,median_error=2.) for s in t.STREAMS}
        for s in ("bad_cal","missing"):
            totals[s]["missing"]=48
        self.assertTrue(t.gate(48,dict(strict=48),totals))
        totals["stress"]["light"] = 0
        self.assertFalse(t.gate(48,dict(strict=48),totals))
