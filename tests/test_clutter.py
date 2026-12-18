"""Geometry, sensing and end-to-end recovery checks for the clutter table."""
import unittest
import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import (SHAPES, HEIGHT, WIDTH, Detection, candidates, layout, free_slots,
                     separation, observe)
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.vision.vision_env import capture


class PlanningTest(unittest.TestCase):
    def test_blocked_sweep_is_skipped(self):
        a = Detection("cube", .49,-.15,.04,0.)
        b = Detection("bar", .49,-.09,.04,0.)
        self.assertGreater(separation(a,b), 0.)
        self.assertEqual(candidates([a,b],{}), [])
        self.assertTrue(candidates([a],{}))

    def test_retry_penalty_and_limit(self):
        a = Detection("cube",.4,-.15,.04,0.)
        b = Detection("bar",.56,-.15,.04,0.)
        self.assertEqual(candidates([a,b],{"cube":1})[0]["index"],1)
        self.assertFalse(candidates([a],{"cube":2}))

    def test_depth_occupancy(self):
        d = np.full((HEIGHT,WIDTH), .39)
        self.assertEqual(free_slots(d),[0,1,2])
        d[HEIGHT//2,WIDTH//2] = .35
        self.assertEqual(free_slots(d),[0,2])

    def test_random_layouts(self):
        for seed in range(50):
            ps = list(layout(np.random.default_rng(seed)).values())
            self.assertTrue(candidates(ps,{}))
            for i,p in enumerate(ps):
                for q in ps[:i]:
                    self.assertGreater(separation(p,q),.0059)


class SortTest(unittest.TestCase):
    def test_recover_without_scene_reset(self):
        env = Table()
        env.setup(96000,miss_once=True)
        with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
            objects = observe(*capture(renderer,env,96000),env.weights)
            self.assertEqual({p.shape for p in objects},set(SHAPES))
            list(env.run_table(renderer))
        self.assertEqual(env.log[0]["reason"],"empty")
        self.assertNotEqual(env.log[0]["target"],env.log[1]["target"])
        self.assertEqual(env.score["count"],3)
        self.assertEqual(len(set(env.delivered.values())),3)
        self.assertEqual(len(env.scans),len(env.log)+1)
        self.assertTrue(all(b["time"]>a["time"] for a,b in zip(env.scans,env.scans[1:])))
        self.assertFalse(any(step["contacts"] for step in env.log))
        self.assertEqual(env.scans[-1]["objects"],[])


if __name__ == "__main__":
    unittest.main()
