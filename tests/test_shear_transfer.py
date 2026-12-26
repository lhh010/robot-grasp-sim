import copy
from pathlib import Path
import unittest

import numpy as np

from robot_grasp.robots import shear_transfer as t


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = t.p.cal.load(Path("experiments/shear_transfer/dev"))

    def test_no_split_overlap(self):
        for table,original in ((t.SEEDS,t.c.SEEDS),(t.DIMS,t.c.DIMS)):
            self.assertTrue(set(table["dev"]).isdisjoint(table["holdout"]))
            for split in table:
                self.assertTrue(set(table[split]).isdisjoint(set(original["dev"])|set(original["holdout"])))
        self.assertTrue(set(t.PHYSICS).isdisjoint(t.p.PHYSICS))
        t.validate(self.rows,"dev")

    def test_counterfactual_requires_identical_prefix(self):
        for field,value in (("shear_N",[0.]*5),("high_steps",1849),("initial","wrong")):
            rows = self.rows.copy()
            rows[0] = copy.deepcopy(rows[0])
            rows[0]["arms"]["so101"]["values"]["90g_mu1.0"][1][field] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                t.validate(rows,"dev")

    def test_matches_online_predictions(self):
        obs = self.rows[0]["input"]
        samples = [.54,.75,.85,1.,.6]
        rng = np.random.default_rng([6050,obs["seed"],0])
        model = t.c.frozen()
        rates = t.choices(obs,samples,model)
        received = [t.c.receive(samples[:3],rng) for _ in range(t.REPEATS)]
        for mode in ("noisy","fallback","learned"):
            self.assertEqual(rates[mode],np.mean([t.c.decide(mode,x,model) for x in received]))

    def test_reject_is_not_action_failure(self):
        row = dict(input=self.rows[0]["input"],arms={"so101":dict(values={})})
        r = t.replay(row,"90g_mu1.0",t.c.frozen())
        self.assertTrue(r["reject"])
        self.assertFalse(r["both_fail"])
        self.assertEqual(r["modes"]["always"]["boost"],0.)

    def test_oracle_accounting(self):
        result = t.summarize(self.rows,"dev")["all"]
        self.assertEqual(result["n"],48)
        self.assertEqual(result["n"],result["oracle"]+result["reject"]+result["both_fail"])
        for scores in result["modes"].values():
            self.assertAlmostEqual(scores["strict"]+scores["decision_loss"],result["oracle"]/48)
