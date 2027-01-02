import json
import unittest

import numpy as np

from robot_grasp.so101 import unload_risk as a


class UnloadTests(unittest.TestCase):
    def test_dataset_separation(self):
        self.assertTrue(set(a.SEEDS["dev"]).isdisjoint(a.SEEDS["holdout"]))
        self.assertTrue(set(a.ITEMS["dev"]).isdisjoint(a.ITEMS["holdout"]))
        training = set(a.sim.SEEDS["dev"])
        for split in a.SEEDS:
            self.assertTrue(training.isdisjoint(a.SEEDS[split]))

    def test_fit_and_replay(self):
        model = a.train(a.ROOT)
        self.assertEqual(model,json.loads((a.ROOT/"model.json").read_bytes()))
        rows = [a.base.load(p) for p in sorted((a.ROOT/"dev").glob("*.xz"))]
        result = a.analyze(rows,"dev",model["tree"])
        self.assertEqual(result,json.loads((a.ROOT/"dev/summary.json").read_bytes()))
        with self.assertRaises(ValueError):
            a.analyze(rows[::-1],"dev",model["tree"])

    def test_train_tie_and_reject_mixed(self):
        x = np.repeat(np.arange(2),4)
        model = a.fit(np.column_stack([x,x]),x)
        self.assertEqual(model["feature"],0)
        signal = np.zeros((660,3))
        signal[:60,0] = .981
        signal[-60:,1:] = .95
        self.assertTrue(a.predict(model,signal))
        self.assertFalse(a.predict({"pads":1,"n":6},signal))
        signal[100,0] = np.nan
        self.assertFalse(a.predict(model,signal))

    def test_no_activation_or_release_leak(self):
        job,z = a.base.load(a.ROOT/"dev/000.xz")
        for mode in a.STREAMS:
            x = a.observe(job,z,mode)
            altered = z.copy()
            altered[:90] = 900
            altered[750:] = 900
            altered[:,3:] = 900
            np.testing.assert_array_equal(x,a.observe(job,altered,mode))
            self.assertEqual(a.features(x).shape,(70,))

    def test_frozen_rule_parity(self):
        for p in sorted((a.ROOT/"dev").glob("*.xz"))[:7]:
            job,z = a.base.load(p)
            for mode,key in (("normal","normal"),("empty","fault")):
                self.assertEqual(a.candidate(a.observe(job,z,mode)),a.sim.evaluate(job,z)[key]["admit"])
