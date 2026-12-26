import copy
import unittest

import numpy as np

from robot_grasp.robots import shear_channel as c


class ChannelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = c.p.cal.load(c.ROOT/"dev")

    def test_training_source(self):
        model = c.train()
        self.assertEqual(model["n"],64*256)
        self.assertEqual(model["positives"],16*256)
        for key in ("center","scale","weights"):
            np.testing.assert_allclose(model[key],c.frozen()[key],rtol=1e-9,atol=1e-10)

    def test_missing_packets(self):
        empty = [None]*3
        np.testing.assert_array_equal(c.features(empty),np.zeros(4))
        self.assertFalse(c.decide("noisy",empty,None))
        self.assertTrue(c.decide("fallback",empty,None))
        for mode in ("noisy","fallback"):
            self.assertFalse(c.decide(mode,[None,.735,None],None))
            self.assertTrue(c.decide(mode,[None,.736,None],None))

    def test_deadline_excludes_late_packets(self):
        trial = object.__new__(c.ChannelTrial)
        trial.mode = "learned"
        trial.model = c.frozen()
        outputs = []
        for late in ([0.,0.],[10.,10.]):
            trial.shear = [.6,.7,.8]+late
            trial.rng = np.random.default_rng(1)
            outputs.append((trial.should_boost(),trial.packets))
        self.assertEqual(outputs[0],outputs[1])
        with self.assertRaises(ValueError):
            c.receive(trial.shear,trial.rng)

    def test_stale_or_incorrect_decisions_rejected(self):
        for k,v in (("packets",[5.]*3),("high_steps",132),("mode","low")):
            rows = self.rows.copy()
            rows[0] = copy.deepcopy(rows[0])
            rows[0]["arms"]["so101"]["values"]["100g_mu1.6"][-1][k] = v
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.validate(rows,"dev")

    def test_paired_accounting(self):
        out = c.summarize(self.rows,"dev")
        self.assertEqual(sum(v["n"] for v in out["available"].values()),32)
        self.assertEqual(out["all"]["n"],32)
        for mode,changes in out["all"]["paired"].items():
            for metric,counts in changes.items():
                scores = out["all"]["modes"]
                self.assertEqual(scores["learned"][metric]-scores[mode][metric],
                                 counts["new"]-counts["removed"])

    def test_separate_cohorts(self):
        for table,previous in ((c.DIMS,c.b.DIMS),(c.SEEDS,c.b.SEEDS)):
            self.assertTrue(set(table["dev"]).isdisjoint(table["holdout"]))
            for split in table:
                self.assertTrue(set(table[split]).isdisjoint(set(previous["dev"])|set(previous["holdout"])))
