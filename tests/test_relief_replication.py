import copy
import json
import lzma
from pathlib import Path
import unittest

from robot_grasp.so101 import relief_replication as r
from robot_grasp.so101 import release_lag as lag
from robot_grasp.so101 import release_hold as hold

ROOT = Path("experiments/relief_replication")


class ReplicationTests(unittest.TestCase):
    def test_historical_hold(self):
        rows = json.loads(lzma.decompress((ROOT/"hold.json.xz").read_bytes()))
        summary = hold.check(rows)
        self.assertEqual(summary,json.loads((ROOT/"hold.json").read_bytes()))
        self.assertTrue(all(r["pair"][0]["sustained_ms"] is not None and
                            r["pair"][1]["sustained_ms"] is None for r in summary))
        rows[0]["runs"][1]["before_retreat"] = "changed"
        with self.assertRaises(ValueError):
            hold.check(rows)

    def test_lag_archive(self):
        rows = json.loads(lzma.decompress((ROOT/"lag.json.xz").read_bytes()))
        self.assertEqual(lag.summarize(rows),json.loads((ROOT/"lag.json").read_bytes()))
        with self.assertRaises(ValueError):
            lag.summarize(rows[:-1])

    def test_recontact_resets_sustained(self):
        samples = [[n,.002,0.] for n in range(461)]
        samples[0][1] = .001
        samples[4][2] = .01
        result = lag.audit(samples)
        self.assertEqual(result["first_ms"],2)
        self.assertEqual(result["sustained_ms"],10)
        with self.assertRaises(ValueError):
            lag.audit(samples[1:])

    def test_five_fixed_groups(self):
        self.assertEqual(len(set(r.ITEMS)),5)
        jobs = r.jobs("holdout")
        self.assertEqual(len(set(jobs)),60)
        self.assertTrue(set(r.SEEDS["holdout"]).isdisjoint(r.SEEDS["dev"]))
        for k in r.amp.SEEDS.values():
            self.assertTrue(set(k).isdisjoint(r.SEEDS["holdout"]))

    def test_all_archives(self):
        for split in r.SEEDS:
            root = ROOT/split
            self.assertEqual(r.summarize(root,split),json.loads((root/"summary.json").read_bytes()))

    def test_bad_scene_and_observer(self):
        x = json.loads(lzma.decompress((ROOT/"dev/000.json.xz").read_bytes()))
        with self.assertRaises(ValueError):
            r.check(x,r.jobs("dev")[1])
        bad = copy.deepcopy(x)
        for run in bad["runs"]:
            run["observed"].append([1])
        with self.assertRaises(ValueError):
            r.check(bad,r.jobs("dev")[0])

    def test_rejection_counted(self):
        args = r.jobs("dev")[0]
        row = dict(args=args,status="clean_observation_reject",runs=[],
                   model=r.amp.f.s.DIGEST,rule=r.amp.g.RULE)
        flags,events = r.check(row,args)
        self.assertEqual(flags,{"n":1,"reject":1})
        self.assertFalse(events)
