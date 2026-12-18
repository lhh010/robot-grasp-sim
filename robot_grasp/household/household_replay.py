"""Replay recognition on the original depth frames; do not re-fit on test scenes."""
from robot_grasp.paths import PROJECT
import json

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter_env import Table
from robot_grasp.household.household_learning import frames, predict_depth, reset_scene
from robot_grasp.vision.rgbd import HEIGHT, WIDTH
from robot_grasp.vision.vision_env import capture

ROOT = PROJECT / "experiments"


def replay():
    folder = ROOT/"household"
    results = json.loads((folder/"results.json").read_text(encoding="utf-8"))["results"]
    originals = {r["seed"]:r for r in results}
    models = []
    for name in ("household_model","household_model_scale_robust"):
        with np.load(folder/(name+".npz"),allow_pickle=False) as f:
            models.append(dict(f))
    for key in ("mean","std","hidden","coef"):
        np.testing.assert_array_equal(models[0][key],models[1][key])
    rows = []
    tables = {}
    for cls,name,variant,i,scale,seed in frames("test",10):
        if (variant,scale) not in tables:
            tables[variant,scale] = Table(variant,household_scale=scale)
        env = tables[variant,scale]
        reset_scene(env,i,seed,scale)
        with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
            depth = capture(renderer,env,seed)[1]
        old,new = (predict_depth(depth,w) for w in models)
        ref = originals[seed]
        assert ref["pred"]==old["category"] and ref["name"]==name
        np.testing.assert_allclose(new["position_m"],old["position_m"])
        np.testing.assert_allclose(new["position_m"],np.array(ref["arms"]["learned_adaptive"]["pose"])[[0,1,3]])
        assert new["wrist_yaw_deg"]==old["wrist_yaw_deg"]
        rows.append(dict(seed=seed,name=name,scale=scale,original=old["category"],
                         calibrated=new["category"],novelty=new["novelty"]))
    summary = {k:sum(r[k]==r["name"] for r in rows) for k in ("original","calibrated")}
    print(summary)
    (folder/"recognition.json").write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    replay()
