"""Simulation and synthetic RGB-D dataset for tabletop visual grasping."""
import argparse

import mujoco as mj
import numpy as np

from robot_grasp.core.elastic import elastic_spec
from robot_grasp.core.lab import quat, START
from robot_grasp.vision.rgbd import (CAMERA, FOV, WIDTH, HEIGHT, SHAPES, MODEL, Detection, NoDetection,
                  fit, geometry)
from robot_grasp.tactile.sensors import SensorCarry, network
from robot_grasp.tactile.sensor_lab import configure


def workcell(shape):
    spec = elastic_spec(True)
    spec.worldbody.add_camera(name="rgbd", pos=CAMERA, fovy=FOV)
    set_shape(spec, shape, "")
    return spec


def set_shape(spec, shape, prefix):
    half = dict(cube=.020, bar=.048, round=.028)[shape]
    core = spec.geom(prefix+"cube_geom")
    core.size[0] = half
    for s in (-1, 1):
        spec.body(f"{prefix}face{s}").geoms[0].size[0] = half
    if shape == "round":
        core.mass = .019
        for s in (-1,1):
            spec.body(prefix+"cube").add_geom(name=f"{prefix}cap{s}", type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[.020,.020,0], pos=[s*half,0,0], mass=.003, condim=4,
                friction=[1.3,.01,.001], rgba=[.95,.69,.28,1])


def capture(renderer, env, seed):
    renderer.disable_depth_rendering()
    renderer.update_scene(env.d, camera="rgbd")
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    depth = renderer.render().copy()
    rng = np.random.default_rng(seed+900000)
    rgb = np.clip(rgb*rng.uniform(.82,1.12)+rng.normal(0, 3., rgb.shape),0,255).astype(np.uint8)
    depth += rng.normal(0, .0007, depth.shape)
    depth[rng.random(depth.shape)<.015] = np.nan
    return rgb, depth


class VisionCell(SensorCarry):
    def __init__(self, shape):
        super().__init__(spec=workcell(shape))
        self.shape = shape
        self.strategy = "robust"
        net = network()
        self.feedback = lambda x: net.forward(x)[0]
        self.caps = []
        if shape == "round":
            self.caps = [self.m.geom(f"cap{s}").id for s in (-1,1)]
            self.parts.update(self.caps)

    def setup(self, seed, hard=False, profile="mixed", shifted=False):
        camera = self.m.camera("rgbd")
        camera.pos[:] = np.array(CAMERA) + ([.001, -.001, 0] if shifted else np.zeros(3))
        camera.quat[:] = quat(1. if shifted else 0.)
        self.hard = hard
        configure(self, seed, profile, "robust")
        rng = np.random.default_rng(seed)
        super().prepare(rng)
        self.m.geom_friction[self.caps,0] = self.mu
        xy = START + rng.uniform([-.055,-.045],[.055,.045])
        yaw = rng.uniform(-32, 32)
        self.reset(xy)
        self.d.qpos[self.cube_q+3:self.cube_q+7] = quat(yaw)
        mj.mj_forward(self.m, self.d)
        self.start = self.yaw = self.plan_input = None

    def truth(self):
        pos = self.d.xpos[self.cube]
        rot = self.d.xmat[self.cube]
        return Detection(self.shape, float(pos[0]), float(pos[1]), float(pos[2]+.02),
                         float(np.degrees(np.arctan2(rot[3],rot[0]))))

    def command(self, detection):
        self.plan_input = detection
        self.start = np.array([detection.x, detection.y])
        self.yaw = detection.yaw

    def trajectory(self):
        p = self.plan_input
        if p is None:
            raise NoDetection("No grasp pose supplied")
        # The object rests on the table, initially with a 1 mm reset clearance.
        h = .5*(p.top-.001)+.004
        return super().trajectory(h, dict(cube=1.5, bar=1.75, round=1.65)[p.shape])


def train(seed, n):
    features, labels = [], []
    for cls, shape in enumerate(SHAPES):
        env = VisionCell(shape)
        with mj.Renderer(env.m, HEIGHT, WIDTH) as renderer:
            for i in range(n):
                sample = seed+cls*n+i
                env.setup(sample)
                image = capture(renderer, env, sample)
                features.append(geometry(*image)[0])
                labels.append(cls)
        print(shape, n, flush=True)
    weights = fit(features, labels)
    np.savez(MODEL, **weights, seed=seed, count=n*len(SHAPES))
    print("Saved", MODEL.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=71000)
    p.add_argument("--samples", type=int, default=100, help="frames per shape")
    args = p.parse_args()
    if args.seed<0 or args.samples<2:
        p.error("Invalid training arguments")
    train(args.seed, args.samples)
