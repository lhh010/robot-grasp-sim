"""Offscreen previews and adaptive pick tests on the two household fixtures."""
import base64
import json

import mujoco as mj

from clutter import ROOT,HEIGHT,WIDTH
from clutter_env import Table
from clutter_lab import attempt
from household import SETS
from vision_lab import png


def preview(env,variant):
    env.setup(96071,"adaptive")
    with mj.Renderer(env.m,400,1000) as r:
        cam = mj.MjvCamera()
        cam.lookat[:] = [.49,-.15,.025]
        cam.azimuth,cam.elevation,cam.distance = 86,-24,.172
        r.update_scene(env.d,camera=cam)
        (ROOT/f"household_{variant}.png").write_bytes(base64.b64decode(png(r.render())))


if __name__=="__main__":
    results = {}
    for variant in SETS:
        env = Table(variant)
        preview(env,variant)
        with mj.Renderer(env.m,HEIGHT,WIDTH) as r:
            results[variant] = [attempt(env,r,s,"adaptive",False) for s in (96071,96072)]
    (ROOT/"household_results.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
