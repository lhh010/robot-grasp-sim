"""Offscreen previews and adaptive pick tests on the two household fixtures."""
from robot_grasp.paths import DATA_DIR, IMAGES
import base64
import json

import mujoco as mj

from robot_grasp.clutter.clutter import HEIGHT, WIDTH
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.clutter.clutter_lab import attempt
from robot_grasp.household.household import SETS
from robot_grasp.vision.vision_lab import png


def preview(env,variant):
    env.setup(96071,"adaptive")
    with mj.Renderer(env.m,400,1000) as r:
        cam = mj.MjvCamera()
        cam.lookat[:] = [.49,-.15,.025]
        cam.azimuth,cam.elevation,cam.distance = 86,-24,.172
        r.update_scene(env.d,camera=cam)
        (IMAGES / f"household_{variant}.png").write_bytes(base64.b64decode(png(r.render())))


if __name__=="__main__":
    results = {}
    for variant in SETS:
        env = Table(variant)
        preview(env,variant)
        with mj.Renderer(env.m,HEIGHT,WIDTH) as r:
            results[variant] = [attempt(env,r,s,"adaptive",False) for s in (96071,96072)]
    (DATA_DIR / "household_results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
