import json
from pathlib import Path
import unittest

from mug_support_transfer import DEV, HOLDOUT, run_case


class SupportTransferTests(unittest.TestCase):
    def test_reference_replays_and_support_order(self):
        seed = 4950104
        stored = [r for r in json.loads(Path("experiments/upright_mug/holdout.json").read_text())
                  if r["seed"] == seed]
        a,b = run_case((seed, ((0, 159), (31, 159))))
        for reference,new in zip(stored,(a,b)):
            for k in ("action","prefix","seconds","peak_N","reason","released"):
                self.assertEqual(reference[k],new[k],k)
        self.assertTrue(a["clean_upright"])
        self.assertTrue(a["first_desk"]["held"])
        self.assertTrue(a["sustained_bottom_while_held"])
        self.assertTrue(b["verified_handle"])
        self.assertFalse(b["first_desk"]["held"])
        self.assertLess(b["first_loss_s"],b["first_desk"]["t_s"])
        self.assertFalse(b["verified_handle_and_upright"])
        self.assertTrue(set(DEV).isdisjoint(HOLDOUT))
