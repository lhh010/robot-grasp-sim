import json
import unittest
from pathlib import Path
import numpy as np
from robot_grasp.robots.robot_bench import ARMS, ITEMS, PROPERTIES, Trial, fixture
from robot_grasp.robots.robot_view import Session


class ArmTests(unittest.TestCase):
    def test_matched_scenes(self):
        for noisy,name in ((False,"results"),(True,"noisy")):
            rows = json.loads(Path(f"experiments/arms/{name}.json").read_text())
            index = {(r["robot"],r["item"],r["seed"]):r for r in rows}
            self.assertEqual(len(index),12*3*len(ITEMS))
            self.assertEqual(len(index),len(rows))
            for seed in range(3190000,3190012):
                start,yaw = fixture(seed)
                errors = set()
                for robot in ("panda","piper","ur5e"):
                    for item in ITEMS:
                        row = index[robot,item,seed]
                        self.assertEqual(row["start"],start.tolist())
                        self.assertEqual(row["yaw"],yaw)
                        self.assertEqual("pose_error_m_deg" in row,noisy)
                        errors.add(tuple(row.get("pose_error_m_deg",())))
                        if row["success"]:
                            self.assertTrue(row["released"] and row["bilateral"])
                            self.assertFalse(row["collision"])
                            self.assertLess(row["error_mm"],35)
                self.assertEqual(len(errors),1)

    def test_each_arm_executes_contact_grasp(self):
        for name,a in ARMS.items():
            with self.subTest(robot=name):
                env = Trial(name,"mug")
                env.reset(42)
                self.assertAlmostEqual(env.m.body_subtreemass[env.body],PROPERTIES["mug"][0])
                obs = env.observe()
                self.assertEqual(len(obs["joints_rad"]),len(a.home))
                self.assertAlmostEqual(obs["gap_m"],.064)
                self.assertEqual(obs["normal_N"].shape,(2,))
                list(env.run())
                self.assertTrue(env.score["success"],env.score)
                self.assertGreater(env.load,0.)
                self.assertGreater(env.peak,.12)

    def test_switch_cancels_motion_and_keeps_scene(self):
        s = Session("panda","egg",17)
        s.noisy = True
        s.play()
        s.step()
        old = s.env.observe()
        s.switch("piper","egg")
        self.assertIsNone(s.action)
        self.assertEqual(s.env.phase,"ready")
        np.testing.assert_array_equal(s.env.observe()["pick_xy_m"],old["pick_xy_m"])
        self.assertEqual(s.env.yaw,fixture(17)[1])
        self.assertEqual(s.env.limit,.78)
