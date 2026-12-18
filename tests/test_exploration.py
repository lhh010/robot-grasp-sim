"""Adaptive exploration decisions and household fixture regression."""
from robot_grasp.paths import DATA_DIR
import json
import unittest

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import HEIGHT, WIDTH
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.exploration.collect_exploration import DATA, SEEDS
from robot_grasp.exploration.exploration import PLANS, policy, feedback
from robot_grasp.household.household import SETS, detect
from robot_grasp.exploration.train_exploration import train
from robot_grasp.vision.vision_env import capture


class ExplorationTest(unittest.TestCase):
    def test_matched_training(self):
        rows = json.loads(DATA.read_text())
        self.assertEqual([r["seed"] for r in rows],list(SEEDS))
        for row in rows:
            self.assertEqual([tuple(s["plan"]) for s in row["results"]],list(PLANS))
        summary = json.loads((DATA_DIR / "exploration_training.json").read_text())
        w = train(rows,summary["best"]["cost"])
        for key in ("first","again"):
            np.testing.assert_allclose(w[key],policy()[key])
        self.assertTrue(any(np.argmax(r["context"]@w["first"])==0 for r in rows))
        self.assertTrue(any(np.argmax(r["context"]@w["first"])>0 for r in rows))

    def test_physical_choices(self):
        env = Table()
        env.setup(96071,"adaptive")
        with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
            list(env.run_table(renderer))
        actions = [s["exploration"] for s in env.scans if "exploration" in s]
        self.assertTrue(any(not a["cycles"] for a in actions))
        self.assertTrue(any(len(a["cycles"])==2 for a in actions))
        for a in actions:
            cycles = a["cycles"]
            self.assertLessEqual(len(cycles),2)
            self.assertAlmostEqual(a["seconds"],sum(t["seconds"] for t in cycles))
            if cycles:
                i = int(cycles[0]["pressure"]==.32)
                gain = feedback(a["context"],cycles[0])@policy()["again"][:,i]
                self.assertEqual(gain>0,len(cycles)==2)

    def test_household(self):
        for variant,items in SETS.items():
            env = Table(variant)
            env.setup(96071,"adaptive")
            with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
                _,depth = capture(renderer,env,96071)
                objects = detect(depth,items)
                self.assertEqual(tuple(p.shape for p in objects),items)
                for p,b in zip(objects,env.bodies):
                    self.assertLess(np.linalg.norm([p.x,p.y]-env.d.xpos[b,:2]),.003)
                list(env.run_table(renderer))
            self.assertEqual(set(env.score["settled"]),set(items))
            self.assertFalse(any(a["contacts"] for a in env.log))


if __name__=="__main__":
    unittest.main()
