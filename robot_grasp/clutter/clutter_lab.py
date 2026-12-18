"""Background benchmark or interactive multi-pick demo."""
from robot_grasp.paths import DATA_DIR
import argparse
import json

import mujoco as mj

from robot_grasp.clutter.clutter import HEIGHT, WIDTH
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.vision.vision_lab import preview


def attempt(env, renderer, seed, strategy, fault, frames=None):
    env.setup(seed,strategy,fault)
    def save_camera(frame, scan):
        if frames is not None:
            frames.append(preview(*frame)[0])
    for _ in env.run_table(renderer,save_camera):
        pass
    row = env.score
    print(seed,strategy,"fault" if fault else "normal",row["count"],
          [(step["target"],step["reason"],step["contacts"]) for step in row["log"]],flush=True)
    return row


def benchmark(seed, n):
    env = Table()
    start = int(env.weights["seed"])
    if seed<start+int(env.weights["count"]) and seed+n>start:
        raise ValueError("Benchmark overlaps clutter training data")
    rows, images = [], []
    with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
        for i in range(n):
            for order, fault in (("plan",False),("nearest",False),("plan",True)):
                images.append([])
                rows.append(attempt(env,renderer,seed+i,order,fault,images[-1]))
    (DATA_DIR / "clutter_results.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    from robot_grasp.clutter.clutter_report import render
    render(rows,images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for name in ("compare","smoke","headless"):
        modes.add_argument("--"+name,action="store_true")
    parser.add_argument("--seed",type=int,default=96000)
    parser.add_argument("--scenes",type=int,default=8)
    parser.add_argument("--order",choices=("plan","nearest","push","joint","risk","active","adaptive"),default="plan")
    parser.add_argument("--household",choices=("mug","bottle"),help="Ball, egg and selected third item")
    parser.add_argument("--miss-once",action="store_true")
    a = parser.parse_args()
    if a.seed < 0 or a.scenes < 1:
        parser.error("invalid seed or scenes")
    if a.compare:
        if a.household:
            parser.error("Use --headless or --smoke for household scenes")
        benchmark(a.seed,a.scenes)
    elif a.headless:
        env = Table(a.household)
        with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
            print(json.dumps(attempt(env,renderer,a.seed,a.order,a.miss_once)))
    else:
        from robot_grasp.clutter.clutter_view import show
        show(a.seed, a.order, a.miss_once, a.smoke, a.household)


if __name__ == "__main__":
    main()
