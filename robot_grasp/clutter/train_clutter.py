"""Fit the RGB-D classifier to individual silhouettes in crowded camera views."""
import argparse
import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import MODEL, PREFIXES, SHAPES, components, layout, reset_scene, scene
from robot_grasp.core.grasp import Cell
from robot_grasp.vision.rgbd import HEIGHT, WIDTH, fit, geometry, project, NoDetection
from robot_grasp.vision.vision_env import capture


def train(seed, count):
    env = Cell(scene().compile())
    features, labels = [], []
    with mj.Renderer(env.m, HEIGHT, WIDTH) as renderer:
        for i in range(count):
            poses = layout(np.random.default_rng(seed+i))
            reset_scene(env, poses)
            rgb, depth = capture(renderer, env, seed+i)
            for d in components(depth):
                # Ground truth is used for training labels only.
                v,u = np.where(np.isfinite(d))
                distances = [np.linalg.norm(np.array(project(p.x,p.y,p.top))-[u.mean(),v.mean()])
                             for p in (poses[s] for s in SHAPES)]
                if min(distances) > 6:
                    continue
                try:
                    features.append(geometry(rgb,d)[0])
                    labels.append(int(np.argmin(distances)))
                except NoDetection:
                    continue
    if len(set(labels)) != 3:
        raise ValueError("Incomplete training data")
    weights = fit(features,labels)
    np.savez(MODEL, **weights, seed=seed, count=count, samples=np.bincount(labels))
    print("Scenes",count,"instances",np.bincount(labels))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=91000)
    p.add_argument("--scenes", type=int, default=100)
    args = p.parse_args()
    train(args.seed,args.scenes)
