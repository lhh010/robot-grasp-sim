"""Risk pricing, sensor inference, physical execution and viewer controls."""
from robot_grasp.paths import DATA_DIR
import json
import unittest

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import HEIGHT, WIDTH
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.clutter.clutter_view import drag_camera, reset_camera, zoom_camera
from robot_grasp.exploration.risk_policy import OFFSETS, load, material, predict, terms


class CameraTest(unittest.TestCase):
    def test_controls(self):
        cam = mj.MjvCamera()
        reset_camera(cam)
        pos = cam.lookat.copy()
        drag_camera(cam,30,20,760)
        self.assertLess(cam.azimuth,135)
        self.assertLess(cam.elevation,-42)
        np.testing.assert_allclose(cam.lookat,pos)
        drag_camera(cam,-30,20,760,True)
        self.assertFalse(np.allclose(cam.lookat,pos))
        zoom_camera(cam,100)
        self.assertAlmostEqual(cam.distance,.28)
        reset_camera(cam,True)
        self.assertLess(cam.elevation,-89)
        reset_camera(cam)
        np.testing.assert_allclose(cam.lookat,pos)
        self.assertAlmostEqual(cam.distance,1.45)


class RiskTest(unittest.TestCase):
    def test_prices(self):
        base = [.6,.2,10.]
        scores = terms(np.array([base,[.7,.2,10],[.6,.3,10],[.6,.2,11]]))@load()["actor"]
        self.assertGreater(scores[1],scores[0])
        self.assertLess(scores[2],scores[0])
        self.assertLess(scores[3],scores[0])

    def test_models(self):
        w = load()
        soft = material(w,[.1,5.,.55,.55])
        stiff = material(w,[.1,2.5,.55,.55])
        self.assertLess(soft[2],stiff[2])
        p = predict(w,np.zeros((2,12)))
        self.assertTrue(np.all((p>=0)&np.isfinite(p)))
        self.assertTrue(np.all(p[:,:2].sum(axis=1)<=1))
        samples = json.loads((DATA_DIR / "risk_samples.json").read_text(encoding="utf-8"))
        self.assertEqual({s["seed"] for s in samples},set(range(84000,84036)))

    def test_rescan_and_probe(self):
        env = Table()
        env.setup(96071,"risk")
        with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
            list(env.run_table(renderer))
        self.assertEqual(len(env.log)+1,len(env.scans))
        self.assertTrue(any("after_probe" in s for s in env.scans))
        for scan,step in zip(env.scans,env.log):
            self.assertIn("forecast",scan)
            if "after_probe" in scan:
                est = scan["after_probe"]
                self.assertEqual(OFFSETS[est["index"]],step["force_offset"])
                self.assertEqual(len(est["alternatives"]),3)
                self.assertIn("material",est)
        env.setup(96071,"joint")
        self.assertEqual(env.force_offset,0.)


if __name__=="__main__":
    unittest.main()
