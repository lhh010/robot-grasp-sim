import copy
import gzip
import json
from pathlib import Path
from unittest.mock import Mock
import unittest

from robot_grasp.so101 import novel_actions as a
from robot_grasp.so101 import novel_frozen as f
from robot_grasp.vision import novel_depth_proposals as vision


def obs(top):
    return dict(candidate=dict(tcp_z_guess_m=top/2,raw_span_m=.030,
                               xy_m=list(vision.CAM[:2]),yaw_deg=0.),
                observation=dict(top_m=top,anisotropy=2.),seed=1,
                identity="control",dimensions_mm=[48,30,20],qpos=[0.])


class NovelFrozenTests(unittest.TestCase):
    def test_roundoff_keeps_exact_roles_and_shape(self):
        expected=f.decision(obs(.018),f.load_model())
        saved=copy.deepcopy(expected)
        saved["probabilities"][0][0]+=2e-16
        f.verify_decision(saved,expected)
        for change in ({"roles":{}},{"probabilities":[saved["probabilities"][0]]},
                       {"probabilities":None}):
            with self.assertRaises(ValueError):
                f.verify_decision(dict(saved,**change),expected)
        saved["probabilities"][0][0]+=1e-7
        with self.assertRaises(ValueError):
            f.verify_decision(saved,expected)

    def test_frozen_weights_and_tamper(self):
        model=f.load_model()
        self.assertEqual(model["training_contexts"],24)
        bad=Mock(spec=Path)
        bad.read_bytes.return_value=f.MODEL.read_bytes()+b" "
        with self.assertRaisesRegex(ValueError,"weight mismatch"):
            f.load_model(bad)

    def test_identity_and_seed_disjoint(self):
        for split in ("train","dev"):
            self.assertTrue(set(f.DIMS).isdisjoint(a.DIMS[split]))
            self.assertTrue(set(f.SEEDS).isdisjoint(a.SEEDS[split]))
        self.assertEqual(len(f.fixtures())*len(f.SEEDS),60)

    def test_policy_no_truth_and_equivalence(self):
        model=f.load_model()
        x=obs(.027)
        y=copy.deepcopy(x)
        y.update(dimensions_mm=[1,2,3],identity="different",seed=999,
                 qpos=[42.],truth={"result":False})
        self.assertEqual(f.decision(x,model),f.decision(y,model))
        self.assertEqual(f.effective(x,2),f.effective(x,3))
        self.assertNotEqual(f.effective(x,0),f.effective(x,3))
        self.assertNotEqual(f.effective(obs(.025),2),f.effective(obs(.025),3))
        p=f.decision(dict(candidate=None),model)
        self.assertEqual({v["executed_as"] for v in p["roles"].values()},{0})

    def test_real_duplicate_effective_action(self):
        # Unrelated historical tall scene, not the v0.81 reserved holdout.
        data=json.loads(gzip.decompress(Path("experiments/novel_height_pick/holdout/rows.json.gz").read_bytes()))
        o=next(x for x in data["inputs"] if x["identity"]=="holdout_3")
        self.assertEqual(f.effective(o,2),f.effective(o,3))
        e=a.ActionTrial(vision.Fixture(o["identity"],"box",tuple(o["dimensions_mm"])))
        left=a.pack(e,a.trial(e,o,2))
        right=a.pack(e,a.trial(e,o,3))
        self.assertEqual(left["result"]["status"],"executed")
        for r in (left,right):
            r["result"].pop("action");r["result"].pop("height_floor_m")
        self.assertEqual(left,right)
