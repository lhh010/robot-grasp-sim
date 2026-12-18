import json
import unittest

import numpy as np

from robot_grasp.robots.transfer_ppo import (ARMS, GRIPS, ITEMS, MODES, OUT, TEST, TRAIN, features,
                          fit, load_models, splits, training_arrays)
from robot_grasp.robots.robot_bench import fixture


class TransferTest(unittest.TestCase):
    def test_refit_and_leave_one_out(self):
        rows = json.loads((OUT/"train.json").read_text())
        self.assertEqual(len(rows),len(ARMS)*len(ITEMS)*len(GRIPS)*len(TRAIN))
        self.assertTrue(set(TRAIN).isdisjoint(TEST))
        models = load_models()
        self.assertEqual(len(models),11)
        for name,robots in splits():
            with self.subTest(actor=name):
                if name.startswith("transfer_"):
                    self.assertEqual(set(ARMS)-set(robots),{name.removeprefix("transfer_")})
                elif name.startswith("independent_"):
                    self.assertEqual(robots,(name.removeprefix("independent_"),))
                x,r = training_arrays(rows,robots)
                np.testing.assert_allclose(fit(x,r),models[name],atol=1e-8)

    def test_paired_evaluation(self):
        rows = json.loads((OUT/"test.json").read_text())
        models = load_models()
        seen = set()
        for row in rows:
            robot,item,seed = row["robot"],row["item"],row["seed"]
            start,yaw = fixture(seed)
            delta = np.random.default_rng([seed,19]).uniform(-1,1,3)*[.005,.005,10.]
            np.testing.assert_allclose(row["pose_error_m_deg"],delta)
            np.testing.assert_allclose(row["start"],start)
            self.assertAlmostEqual(row["yaw"],yaw)
            x = features(robot,item,start+delta[:2],yaw+delta[2])
            for mode in row["modes"]:
                key = robot,item,seed,mode
                self.assertNotIn(key,seen)
                seen.add(key)
                if mode=="rule":
                    self.assertEqual(GRIPS[row["action"]],.435)
                else:
                    actor = models[mode if mode=="shared" else mode+"_"+robot]
                    self.assertEqual(row["action"],int(np.argmax(x@actor)))
            if row["success"]:
                self.assertTrue(row["released"] and row["bilateral"])
                self.assertFalse(row["collision"])
                self.assertGreater(row["peak_mm"],120)
                self.assertLess(row["error_mm"],35)
        self.assertEqual(seen,{(a,i,s,m) for a in ARMS for i in ITEMS for s in TEST for m in MODES})
