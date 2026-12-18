import unittest
import json
import numpy as np
from robot_grasp.mug.mug_policy import ACTIONS, ROOT, fit, matched, rank
from robot_grasp.mug.mug_benchmark import TEST
from robot_grasp.mug.mug_direction import Directional


class DirectionTests(unittest.TestCase):
    def test_mixed_does_not_count_as_handle(self):
        pairs = {"body/handle":2,"handle/rim":1,"handle/handle":2}
        self.assertTrue(matched("bridge",pairs))
        self.assertFalse(matched("handle",pairs))
        self.assertFalse(matched("rim",pairs))
        self.assertFalse(matched("bridge",{"handle/handle":20}))

    def test_tactile_cap(self):
        from unittest.mock import patch
        env = Directional.__new__(Directional)
        env.guard = env.use_boost = True
        with patch("robot_grasp.household.mug_grasp_samples.LoggedMug.sense",return_value=np.ones(5)*3):
            env.sense()
            self.assertAlmostEqual(env.boost,.075)
        with patch("robot_grasp.household.mug_grasp_samples.LoggedMug.sense",return_value=np.ones(5)*-3):
            env.sense()
            self.assertEqual(env.boost,0.)

    def test_refit_and_replay(self):
        rows = [json.loads(line) for line in (ROOT/"train.jsonl").read_text().splitlines()]
        with self.assertRaises(ValueError):
            fit(rows[:-1])
        model = fit(rows)
        self.assertFalse(set(model["seeds"]) & {s for s,_ in TEST})
        with np.load(ROOT/"policy.npz") as weights:
            np.testing.assert_allclose(model["coef"],weights["coef"],atol=1e-9)
            results = json.loads((ROOT/"results.json").read_text())
            for row in results:
                x,y,a,s = row["obs"]
                p = row["policy"].removesuffix("_old")
                choice = rank(([x,y],a,s),weights,None if p=="auto" else p)
                self.assertEqual(choice,row["action"])
                self.assertEqual(ACTIONS[choice][0],row["part"])
                self.assertEqual(row["confirmed"],row["success"] and matched(row["part"],row["lift"]))

    def test_paired_controls(self):
        results = json.loads((ROOT/"results.json").read_text())
        by_key = {(r["policy"],r["seed"]):r for r in results}
        self.assertEqual(len(by_key),len(TEST)*10)
        for seed,scale in TEST:
            for name in ("auto","body","rim","handle","bridge"):
                guard,old = (by_key[name+suffix,seed] for suffix in ("","_old"))
                self.assertEqual(guard["scale"],scale)
                self.assertEqual(guard["action"],old["action"])
                self.assertTrue(guard["guard"])
                self.assertFalse(old["guard"])
