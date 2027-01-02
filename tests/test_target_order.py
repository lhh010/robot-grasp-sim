import json
import lzma
import unittest
from unittest.mock import patch

from robot_grasp.so101 import target_order as p


class TargetOrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(lzma.decompress(f.read_bytes()))
                    for f in sorted((p.ROOT/"dev").glob("*.xz"))]

    def test_cohort(self):
        self.assertEqual(len(p.jobs("holdout")),420)
        self.assertFalse(set(p.ITEMS["dev"]) & set(p.ITEMS["holdout"]))
        self.assertFalse(set(p.SEEDS["dev"]) & set(p.SEEDS["holdout"]))
        with self.assertRaises(ValueError):
            p.analyze(self.rows[::-1],"dev")

    def test_archive_and_gate(self):
        result,_ = p.analyze(self.rows,"dev")
        self.assertEqual(result,json.loads((p.ROOT/"dev/summary.json").read_bytes()))
        if result["passed"]:
            p.guard(p.ROOT)
            with patch.object(p,"manifest",return_value={}):
                with self.assertRaisesRegex(ValueError,"changed"):
                    p.guard(p.ROOT)
        else:
            with self.assertRaisesRegex(ValueError,"gate failed"):
                p.guard(p.ROOT)

    def test_no_extra_read(self):
        frames = self.rows[0]["frames"]
        first = {"front":frames["front"]}
        for mode in ("rank","fixed"):
            self.assertEqual(p.select(first,mode),p.select(frames,mode))
            if p.select(first,mode)["index"] is not None:
                self.assertEqual(p.select(first,mode+"_retry"),p.select(first,mode))

    def test_no_identity(self):
        for row in self.rows:
            if row["job"][-1]=="blank-blank":
                self.assertIsNone(p.select(row["frames"],"rank_retry")["index"])

    def test_filter_and_rank(self):
        near = dict(margin=.001,top=.036)
        far = dict(margin=.010,top=.038)
        for risk in (near, dict(far,top=.052),dict(far,margin=.006)):
            with patch.object(p,"observe"), patch.object(p,"fit",side_effect=[risk,far,risk,far]):
                self.assertEqual(p.select({"front":None},"fixed")["index"],0)
                self.assertEqual(p.select({"front":None},"rank")["index"],1)

    def test_truth_only_scores(self):
        row = self.rows[0]
        d = p.select(row["frames"],"rank_retry")
        self.assertIsNotNone(d["index"])
        fake = dict(row["truth"],items=[dict(x,eligible=False) for x in row["truth"]["items"]])
        self.assertEqual(p.score(d,fake),"support_or_identity")
        result = p.evaluate(dict(row,truth=fake),{k:[] for k in p.MODES})
        self.assertEqual(result["rank_retry"]["attempts"],d["attempts"])

    def test_mirrored_eligibility(self):
        for i in (1,2,3,4):
            eligibility = lambda row: [x["eligible"] for x in row["truth"]["items"]]
            self.assertEqual(eligibility(self.rows[i]),eligibility(self.rows[i+14])[::-1])
