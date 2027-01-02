import json
import lzma
import tempfile
import unittest
from pathlib import Path

from robot_grasp.so101 import dual_plate_transfer as p


class DualPlateTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.smoke=json.loads((p.ROOT/"smoke.json").read_text())
        cls.raw=json.loads(lzma.decompress((p.ROOT/"smoke-raw.xz").read_bytes()))

    def test_cohorts(self):
        self.assertEqual(len(p.jobs("dev")),72)
        self.assertEqual(len(p.jobs("holdout")),648)
        self.assertFalse(set(p.SEEDS["dev"])&set(p.SEEDS["holdout"]))
        self.assertEqual({a+b for a,b in p.PAIRS},{183})

    def test_analytic_alias(self):
        sep=(135,48,183)
        bridged=(155-20,28+20,183)
        self.assertEqual(sep,bridged)
        self.assertTrue(p.classify(sep,True,"left"))
        self.assertTrue(p.classify(bridged,True,"checked"))
        self.assertIsNone(p.classify(bridged,False,"checked"))

    def test_strict_unloading_budget(self):
        self.assertLess(p.mass_upper(135,5.999),145)
        self.assertEqual(p.mass_upper(135,6),145)
        self.assertLess(p.mass_upper(140,.999),145)
        self.assertEqual(p.mass_upper(140,1),145)
        for x in (None,float("nan"),-1):
            self.assertIsNone(p.mass_upper(135,x))

    def test_positive_control(self):
        z=self.smoke[0]
        self.assertTrue(z["visible"])
        self.assertTrue(z["streams"]["stress"]["checked"])
        self.assertAlmostEqual(z["plate"][0],135,places=3)
        self.assertAlmostEqual(z["transfer"],0,places=3)

    def test_reverse_transfer_and_straddle(self):
        a,b,c=self.smoke[3:]
        self.assertAlmostEqual(a["plate"][0],155,places=3)
        self.assertGreater(b["transfer"],10)
        self.assertLess(b["plate"][0],145)
        self.assertGreater(c["target_plate"][1],10)
        for z in (b,c):
            self.assertFalse(z["visible"])
            self.assertTrue(z["streams"]["stress"]["left"])
            self.assertIsNone(z["streams"]["stress"]["checked"])
            self.assertLess(z["balance"],2)

    def test_faults(self):
        z=self.smoke[3]
        self.assertIsNone(z["streams"]["missing"]["checked"])
        self.assertIsNone(z["streams"]["bad_cal"]["checked"])
        self.assertIsNone(z["streams"]["left_low"]["checked"])
        self.assertTrue(z["streams"]["common_low"]["checked"])

    def test_raw_trace(self):
        for row,datum in zip(self.raw,self.smoke,strict=True):
            self.assertEqual(len(row["trace"]),800)
            self.assertEqual(p.evaluate(row),datum)
            self.assertLess(datum["speed"],.002)

    def test_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            (path/"dev").mkdir()
            (path/"dev/summary.json").write_text('{"passed":false}')
            with self.assertRaisesRegex(ValueError,"development gate failed"):
                p.check_dev(path)


if __name__=="__main__":
    unittest.main()
