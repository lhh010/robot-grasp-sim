import gzip
import json
from pathlib import Path
import unittest

from robot_grasp.so101 import novel_actions as a
from robot_grasp.so101 import novel_exit as n
from robot_grasp.vision import novel_depth_proposals as vision


class NovelExitTests(unittest.TestCase):
    def test_delayed_samples_and_trigger(self):
        d=n.Detector()
        got=[]
        for i in range(100):
            r=d.deliver(i,"lift")
            if r: got.append(r)
            d.sample(i,"lift",(.2,.2) if i<30 else (0.,0.))
        self.assertEqual(len(got),1)
        self.assertEqual(got[0]["sample_step"],40)
        self.assertEqual(got[0]["command_step"],61)

    def test_no_new_alarm_during_release(self):
        d=n.Detector()
        for i in range(100):
            self.assertIsNone(d.deliver(i,"lift" if i<60 else "release"))
            d.sample(i,"lift" if i<60 else "release",(.2,.2) if i<30 else (0.,0.))
        self.assertIsNone(d.alarm)

    def test_rate_limited_open(self):
        self.assertAlmostEqual(n.ramp(-.46,2.),-.41)
        self.assertAlmostEqual(n.ramp(1.99,2.),2.)
        self.assertAlmostEqual(n.ramp(.3,0.),.25)

    def test_splits_and_gate(self):
        self.assertTrue(set(n.DIMS["dev"]).isdisjoint(n.DIMS["holdout"]))
        self.assertTrue(set(n.SEEDS["dev"]).isdisjoint(n.SEEDS["holdout"]))
        d={k:dict(new=0,removed=0) for k in ("strict","collision","release_failure","high_load")}
        self.assertIsNone(n.select({"both":d}))
        d["collision"]["removed"]=1
        self.assertEqual(n.select({"both":d}),"both")
        d["strict"]["removed"]=1
        self.assertIsNone(n.select({"both":d}))

    def test_shadow_same_runtime(self):
        data=json.loads(gzip.decompress(Path("experiments/novel_height_pick/dev/rows.json.gz").read_bytes()))
        o=next(x for x in data["inputs"] if x["identity"]=="dev_0")
        item=vision.Fixture(o["identity"],"box",tuple(o["dimensions_mm"]))
        plain=a.ActionTrial(item)
        p=a.pack(plain,a.trial(plain,o,n.ACTION))
        e=n.ExitTrial(item)
        e.mode="shadow"
        q=a.pack(e,a.trial(e,o,n.ACTION))
        self.assertEqual(q["result"].pop("nominal_success"),p["result"]["success"])
        self.assertEqual(q,p)
        self.assertFalse(e.exit["aborted"])
