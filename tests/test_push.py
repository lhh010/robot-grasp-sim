"""Push selection, rejection and physical recovery on a blocked RGB-D scene."""
import unittest

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import Detection, HEIGHT, WIDTH, candidates, center, half, axes
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.core.grasp import START
from robot_grasp.clutter.push_grasp import moved, plan_push, STOP_FORCE


class PushPlanningTest(unittest.TestCase):
    def setUp(self):
        self.pair = [Detection("cube", .49,-.15,.04,0.),
                     Detection("bar", .49,-.09,.04,0.)]

    def test_robust_opening(self):
        self.assertFalse(candidates(self.pair, {}))
        plan = plan_push(self.pair, {}, [])
        i = plan["index"]
        for error in (-6,0,4):
            future = self.pair.copy()
            p = moved(future[i], np.array(plan["direction"])*(plan["mm"]+error)/1000)
            future[i] = p
            self.assertTrue(candidates(future, {}))
            self.assertTrue(np.all(abs(center(p)-START)+abs(axes(p.yaw).T)@half(p)<[.15,.125]))

    def test_skip_unnecessary_and_unsafe_pushes(self):
        a,b = self.pair
        self.assertIsNone(plan_push([a,moved(b,[0,.04])],{},[]))
        self.assertIsNone(plan_push([a,moved(b,[0,-.02])],{},[]))
        self.assertIsNone(plan_push(self.pair, {"cube":2,"bar":2}, []))
        stop = dict(target="cube",reason="force")
        self.assertIsNone(plan_push(self.pair, {"bar":2}, [stop]))
        self.assertIsNone(plan_push(self.pair, {}, [stop,stop]))

    def test_push_and_rescan(self):
        env = Table()
        env.setup(96014,"push")
        with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
            list(env.run_table(renderer))
        self.assertEqual(len(env.scans),len(env.log)+1)
        i = next(i for i,s in enumerate(env.log) if s.get("kind")=="push")
        step = env.log[i]
        self.assertFalse(env.scans[i]["candidates"])
        self.assertTrue(env.scans[i+1]["candidates"])
        self.assertEqual(step["reason"],"pushed")
        self.assertTrue(0 < step["peak_N"] <= STOP_FORCE)
        self.assertLess(abs(step["achieved_mm"]-step["choice"]["mm"]),6)
        self.assertFalse(step["contacts"])
        self.assertLess(step["other_motion_mm"],1)
        self.assertIn(step["target"],env.score["settled"])
        self.assertGreaterEqual(env.score["count"],2)


if __name__=="__main__":
    unittest.main()
