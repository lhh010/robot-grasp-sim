import unittest
import json
import lzma
from pathlib import Path
from robot_grasp.so101 import grip_transfer as a


class GripTransferTests(unittest.TestCase):
    def test_cohort(self):
        self.assertEqual(len(set(a.jobs("holdout"))),200)
        self.assertFalse(set(a.SEEDS["dev"]) & set(a.SEEDS["holdout"]))

    def test_seed_paired_counts(self):
        def arm(success,peak):
            return dict(success=success,peak=peak,alarm=False,collision=False,
                        released=True,high_steps=1,normal_Ns=1,drive_Ns=1,initial_Ns=.1)
        rows = [dict(args=k,status="candidate",stock=arm(False,3),early=arm(True,2))
                for k in a.jobs("dev")]
        r = a.report(rows)
        self.assertEqual(r["delta95"],[32.,32.])
        self.assertEqual((r["saved"],r["lost"]),(32,0))
        self.assertFalse(r["peak_increases"])

    def test_development_prefix(self):
        p=Path("experiments/grip_transfer/dev/000.xz")
        row=json.loads(lzma.decompress(p.read_bytes()))
        args=a.jobs("dev")[0]
        pair=a.pair(row,args)
        self.assertAlmostEqual(pair["early"]["initial_Ns"],.17)
        self.assertAlmostEqual(pair["stock"]["initial_Ns"],.12)
        row["results"]["early"]["values"][a.e.KEY][0]["telemetry"]["trace"][0][2]+=1
        with self.assertRaisesRegex(ValueError,"pre-lift"):
            a.pair(row,args)
