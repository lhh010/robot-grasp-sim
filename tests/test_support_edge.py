import json
import lzma
import unittest
from unittest.mock import patch

import numpy as np

from robot_grasp.so101 import support_edge as study


class EdgeTests(unittest.TestCase):
    def test_replay_and_gate(self):
        rows = [json.loads(lzma.decompress(p.read_bytes()))
                for p in sorted((study.ROOT/"dev").glob("*.xz"))]
        result = study.analyze(rows,"dev")
        self.assertEqual(result,json.loads((study.ROOT/"dev/summary.json").read_bytes()))
        with self.assertRaisesRegex(ValueError,"development gate failed"):
            study.guard(study.ROOT)
        with self.assertRaises(ValueError):
            study.analyze(rows[:-1],"dev")

    def test_columns_not_pixels(self):
        points = np.tile([0.,-.02,.001],(8,1))
        points[-1,2] = .003
        c = dict(center=[0.,0.],half=[.02,.02])
        with patch.object(study,"low_cloud",return_value=(np.arange(8)//2,points)):
            self.assertEqual(study.columns(None,c),4)
        with patch.object(study,"low_cloud",return_value=(np.arange(8),points)):
            self.assertEqual(study.columns(None,c),7)

    def test_missing_input(self):
        empty = study.vision.encode(np.zeros((study.N,study.N,3),dtype="u1"))
        depth = study.vision.encode(np.zeros((study.N,study.N),dtype="<u2"))
        decision = study.decide({"top":[empty,depth]})
        self.assertFalse(decision["edge"])
        self.assertIsNone(decision["columns"])

    def test_cohorts(self):
        self.assertEqual(len(study.jobs("holdout")),240)
        self.assertTrue(set(study.SEEDS["dev"]).isdisjoint(study.SEEDS["holdout"]))
        self.assertTrue(set(study.ITEMS["dev"]).isdisjoint(study.ITEMS["holdout"]))
