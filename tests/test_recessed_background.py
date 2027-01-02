import json
import lzma
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from robot_grasp.so101 import recessed_background as exp


class RecessedBackgroundTests(unittest.TestCase):
    def test_pack_rejects_invalid_and_far(self):
        raw = np.array([np.nan, np.inf, -1., 0., .29, 6.55, 4.])
        self.assertEqual(exp.pack_depth(raw, 4.).tolist(), [0, 0, 0, 0, 2900, 0, 0])

    def test_frozen_cohorts_disjoint(self):
        d, h = exp.jobs("dev"), exp.jobs("holdout")
        self.assertEqual(len(d), 32)
        self.assertEqual(len(h), 240)
        self.assertTrue(set(x[0] for x in d).isdisjoint(x[0] for x in h))
        self.assertTrue(set(x[1:5] for x in d).isdisjoint(x[1:5] for x in h))

    def test_smoke_archive(self):
        r = json.loads((exp.ROOT/"smoke.json").read_text())
        self.assertTrue(r["passed"])
        self.assertEqual(r["audit"]["hidden"][0]["label"], "no_return")
        self.assertEqual(r["audit"]["hidden"][0]["packed_m"], 0)
        self.assertFalse(r["audit"]["hidden"][0]["free"])
        self.assertTrue(r["audit"]["shown"][0]["free"])
        for mode in exp.MODES:
            self.assertFalse(r["audit"][mode][1]["free"])
            self.assertEqual(r["audit"][mode][1]["label"], "block")

    def test_guard_rejects_negative_development(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"dev").mkdir()
            (p/"smoke.json").write_text('{"passed":true}')
            (p/"dev/summary.json.xz").write_bytes(lzma.compress(b'{"passed":false}'))
            with self.assertRaisesRegex(ValueError, "development gate failed"):
                exp.guard(p)

    def test_guard_rejects_digest_change(self):
        with patch.object(exp, "manifest", return_value={"changed": "yes"}):
            with self.assertRaisesRegex(ValueError, "frozen input changed"):
                exp.guard(exp.ROOT)

    def test_development_archive_replay(self):
        result = exp.run(exp.ROOT,"dev",False)
        self.assertTrue(result["passed"])
        self.assertEqual(result["clear_n"], 8)
        self.assertEqual(result["bad_returns"], 0)

    def test_holdout_archive_replay(self):
        result = exp.run(exp.ROOT,"holdout",False)
        self.assertEqual(len(result["cases"]), 240)
        # A valid archive may record a negative result; never promote on test data.
        self.assertEqual(result["passed"], all(result["gate"].values()))

    def test_truth_not_needed_for_decision(self):
        with lzma.open(exp.ROOT/"dev/frames.json.xz","rt") as f:
            r=json.load(f)[0]
        frames={v:exp.decode(r["frames"]["shown"][v], r["clips"][1])[0] for v in ("top","low")}
        decision=exp.edge.decide(frames)
        self.assertEqual(decision,exp.edge.decide(frames))
        self.assertNotIn("truth",decision)


if __name__ == "__main__":
    unittest.main()
