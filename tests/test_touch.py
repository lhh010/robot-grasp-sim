"""Pre-closure contact limits, no label leakage, and matched evaluation."""
from robot_grasp.paths import DATA_DIR
import json
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.exploration.active_touch import MM_LIMIT, TOUCH_LIMIT
from robot_grasp.clutter.clutter import WIDTH, HEIGHT
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.clutter.joint_report import touch_metrics
from robot_grasp.exploration.touch_policy import infer, readings


class TouchTest(unittest.TestCase):
    def test_signals_only(self):
        rows = json.loads((DATA_DIR / "active_samples.json").read_text(encoding="utf-8"))
        self.assertEqual({r["seed"] for r in rows},set(range(85000,85036)))
        r = next(r for r in rows if r["touch"]["result"]=="ok")
        original = infer(r["touch"],r["shape"],r["prior"]["damage"])
        changed = dict(r["touch"],material=[1.,1.,1.],reason="damage")
        self.assertEqual(original,infer(changed,r["shape"],r["prior"]["damage"]))
        self.assertTrue(np.isfinite(readings(changed)).all())
        self.assertTrue(0 < original["damage"] < 1)
        self.assertTrue(.50 <= original["cap"] <= .76)

    def test_matched_forecasts(self):
        scan = dict(touch=dict(result="ok",seconds=2.),forecast=dict(damage=.25),
                    before_close=dict(damage=.75,material=[.08,1.,300.]))
        rows = [dict(scans=[scan,{},{}],log=[dict(reason="damage",material=[.08,1.,300.]),
                                             dict(reason="pushed")])]
        result = touch_metrics(rows)
        self.assertEqual(result["completed"],1)
        self.assertEqual(result["forecast"]["brier"],.75**2)
        self.assertEqual(result["before_close"]["brier"],.25**2)

    def test_physical_contact(self):
        env = Table()
        env.setup(96071,"active")
        with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
            list(env.run_table(renderer))
        probes = [s for s in env.scans if "before_close" in s]
        self.assertTrue(probes)
        for s in probes:
            t = s["touch"]
            self.assertGreater(max(t["press"][:2]),max(t["touch"][:2]))
            self.assertGreater(t["press"][2],t["touch"][2])
            self.assertLessEqual(t["mm"],MM_LIMIT)
            self.assertLessEqual(t["peak"],TOUCH_LIMIT)
            self.assertAlmostEqual(t["seconds"],2.06)
        self.assertEqual(len(env.scans),len(env.log)+1)

    def test_limit_prevents_closure(self):
        env = Table()
        env.setup(96071,"active")
        with patch("robot_grasp.exploration.active_touch.TOUCH_LIMIT",.015), mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
            run = env.run_table(renderer)
            for _ in run:
                if env.log:
                    break
            run.close()
        self.assertEqual(env.log[0]["reason"],"touch_limit")
        self.assertIsNone(env.log[0]["probe"])
        self.assertNotIn("before_close",env.scans[0])
        self.assertGreater(sum(env.d.qpos[7:9]),.07)


if __name__=="__main__":
    unittest.main()
