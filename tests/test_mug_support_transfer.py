import json
from pathlib import Path
import unittest

from robot_grasp.so101.upright_mug_trial import run_case as run_upright
from robot_grasp.so101.mug_support_transfer import DEV, HOLDOUT, run_case


class SupportTransferTests(unittest.TestCase):
    def test_reference_replays_and_support_order(self):
        seed = 4950104
        records = json.loads(Path("experiments/upright_mug/holdout.json").read_text(encoding="utf-8"))
        stored = [r for r in records if r["seed"] == seed and r["height_mm"] == 0]
        self.assertCountEqual([r["shift_mm"] for r in stored], [0, 31])
        archive = {r["shift_mm"]: r for r in stored}
        a, b = run_case((seed, ((0, 159), (31, 159))))
        original = run_upright((seed, ((0, 0), (31, 0))))
        self.assertEqual([r["shift_mm"] for r in original], [0, 31])
        for reference, new in zip(original, (a, b)):
            archived = archive[reference["shift_mm"]]
            # Historical state hashes depend on the runtime. Verify task invariants
            # across environments and exact state parity within one runtime.
            for k in ("seed", "shift_mm", "success", "clean_upright", "verified_bilateral_handle"):
                self.assertEqual(archived[k], reference[k], k)
            self.assertEqual(reference["verified_bilateral_handle"], new["verified_handle"])
            self.assertEqual(reference["clean_upright"], new["clean_upright"])
            self.assertTrue(reference["prefix"])
            for k in ("seed", "shift_mm", "action", "prefix", "seconds", "peak_N",
                      "reason", "released", "success", "collision"):
                self.assertEqual(reference[k], new[k], k)
        self.assertTrue(a["clean_upright"])
        self.assertTrue(a["first_desk"]["held"])
        self.assertTrue(a["sustained_bottom_while_held"])
        self.assertTrue(b["verified_handle"])
        self.assertFalse(b["first_desk"]["held"])
        self.assertLess(b["first_loss_s"],b["first_desk"]["t_s"])
        self.assertFalse(b["verified_handle_and_upright"])
        self.assertTrue(set(DEV).isdisjoint(HOLDOUT))
