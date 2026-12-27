import copy
import gzip
import json
from pathlib import Path
import unittest

from robot_grasp.so101 import episode_check as check

cli = check.cli
DEV = Path("experiments/single_episode/dev")


class EpisodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = json.loads(gzip.decompress((DEV/"clear/box-0-00.json.gz").read_bytes()))

    def test_both_policies(self):
        cli.verify(self.row)
        summary = cli.summary(self.row)
        self.assertEqual(set(summary["actions"]),{"boost100","combined"})
        self.assertTrue(all(v["status"]=="success" for v in summary["actions"].values()))

    def test_bad_model_and_frame_time(self):
        for field in ("sha","time"):
            row = copy.deepcopy(self.row)
            if field=="sha":
                row["model_sha256"] = "changed"
            else:
                row["frames"][0]["step"] += 1
            with self.assertRaises(ValueError):
                cli.verify(row)

    def test_invalid_inputs(self):
        for width in (10,81):
            with self.assertRaises(ValueError):
                cli.run("box",width,30,"60g_mu1.6",1,"clean")

    def test_rejection_before_action(self):
        row = cli.run("cylinder",42,40,"60g_mu1.6",6190001,"permanent")
        summary = cli.summary(row)
        self.assertEqual(summary["wait_ms"],102)
        for action in summary["actions"].values():
            self.assertFalse(action["executed"])
            self.assertTrue(action["flags"]["reject"])

    def test_held_out_cohorts(self):
        self.assertFalse(set(check.SIZES["dev"])&set(check.SIZES["holdout"]))
        self.assertFalse(set(check.SEEDS["dev"])&set(check.SEEDS["holdout"]))
        for sizes in cli.f.DIMS.values():
            self.assertFalse(set(sizes)&{(w,w,h) for w,h in check.SIZES["holdout"]})

    def test_independent_executions(self):
        for j in range(4):
            a,b = check.read_pair(DEV,"dev","box",0,j)
            if a["extra_frame"]:
                self.assertFalse(b["actions"]["boost100"]["executed"])
            else:
                self.assertEqual(a["actions"],b["actions"])
