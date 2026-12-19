"""Perception-only SO-101 audit: mug-like rim/cavity plus protrusion."""
import argparse
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.robots import robot_bench as bench
from robot_grasp.so101.mug_rgbd_planning import (
    CAMERA, CAMERA_RECORD, FOV, ORIGIN, PIXELS, NoEstimate, PickEstimate,
    backproject, capture, estimate_mug,
)
from robot_grasp.robots.continuous_transfer import TARGET, write_json

SPLITS = {
    "development": (range(5190100, 5190105), (.8, 1., 1.2)),
    "holdout": (range(5210100, 5210112), (.75, .9, 1., 1.1, 1.25)),
}
CONTROLS = ("cube", "ball", "bottle", "egg", "empty", "open_no_handle", "closed_with_handle")


def estimate_open_mug(depth):
    """Return an estimate only for a visible open round cup with a protrusion.

    This is a geometric gate, not a learned category classifier. It takes
    metric depth only and does not receive fixture dimensions or labels.
    """
    depth = np.asarray(depth)
    if depth.shape != (PIXELS, PIXELS):
        raise ValueError("wrong depth resolution")
    z = ORIGIN[2] - depth
    rows, cols = np.nonzero(np.isfinite(z) & (z > .004) & (z < .085))
    if len(rows) < 350:
        raise NoEstimate("foreground area")
    if min(rows.min(), cols.min()) < 2 or max(rows.max(), cols.max()) >= PIXELS - 2:
        raise NoEstimate("truncated foreground")
    xy = backproject(cols, rows, depth[rows, cols])
    heights = z[rows, cols]
    top = xy[heights >= np.quantile(heights, .99) - .0015]
    if len(top) < 50:
        raise NoEstimate("rim evidence")
    # The upper lip is above the handle. Use only the upper band to estimate
    # the main cylinder center and radius. A candidate must enclose a recess.
    center = (np.quantile(top, .05, axis=0) + np.quantile(top, .95, axis=0)) / 2
    radii = np.linalg.norm(top - center, axis=1)
    radius = float(np.median(radii))
    if not .010 <= radius <= .023:
        raise NoEstimate("rim radius")
    ring = top[(radii > .8 * radius) & (radii < 1.2 * radius)] - center
    sector = np.floor((np.arctan2(ring[:, 1], ring[:, 0]) + np.pi) * 6 / np.pi)
    if len(np.unique(sector.astype(int) % 12)) < 10:
        raise NoEstimate("rim coverage")
    # Require measured foreground returns below the rim; missing depth
    # or an empty center does not count as a cavity.
    interior_z = heights[np.linalg.norm(xy - center, axis=1) < .50 * radius]
    if len(interior_z) < 30:
        raise NoEstimate("no measured cavity")
    if np.median(interior_z) >= np.median(np.sort(heights)[-50:]) - .55 * radius:
        raise NoEstimate("insufficient cavity")
    if np.mean(interior_z < np.max(heights) - .55 * radius) < .90:
        raise NoEstimate("obstructed cavity")
    offsets = xy - center
    outer = offsets[np.linalg.norm(offsets, axis=1) > 1.55 * radius]
    if len(outer) < 30:
        raise NoEstimate("handle not located")
    tip = np.mean(outer, axis=0)
    norm = np.linalg.norm(tip)
    if norm < 1.5 * radius:
        raise NoEstimate("ambiguous handle direction")
    yaw = float(np.rad2deg(np.arctan2(tip[1], tip[0])))
    if abs(yaw) > 45.:
        raise NoEstimate("handle direction outside benchmark envelope")
    return PickEstimate(float(center[0]), float(center[1]), yaw, len(outer))


def make_scene(label, scale=1.):
    """Known labels and scale are fixture inputs only, never predictor inputs."""
    make_spec, configure = bench.robot_spec, bench.configure
    item = "mug" if label in ("open_no_handle", "closed_with_handle") else (
        "cube" if label == "empty" else label
    )

    def spec_with_camera(arm):
        spec = make_spec(arm)
        spec.worldbody.add_camera(name=CAMERA, pos=ORIGIN, quat=[1, 0, 0, 0], fovy=FOV)
        return spec

    def configure_scene(spec, variant, *, single):
        result = configure(spec, variant, single=single, scale=scale)
        if label == "open_no_handle":
            for i in range(10):
                spec.delete(spec.geom(f"mug_handle_{i}"))
        elif label == "closed_with_handle":
            spec.body("cube").add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[.016, .001, 0], pos=[0, 0, .019], rgba=[.12, .76, .59, 1], mass=0)
        return result

    with patch.object(bench, "robot_spec", new=spec_with_camera), patch.object(
        bench, "configure", new=configure_scene
    ):
        return bench.Trial(TARGET, item)


def evaluate(depth, e, label, scale, seed):
    row = dict(label=label, scale=scale, seed=seed,
               truth_xy_m=e.start.tolist() if label != "empty" else None,
               truth_yaw_deg=e.yaw if label != "empty" else None)
    for name, estimator in (("v032", estimate_mug), ("rim_gate", estimate_open_mug)):
        try:
            pick = estimator(depth)
        except NoEstimate as exc:
            row[name] = dict(estimate=None, reason=str(exc))
            continue
        row[name] = dict(estimate=asdict(pick), reason=None)
        if label == "mug":
            row[name].update(
                xy_error_mm=float(1000 * np.linalg.norm([pick.x_m, pick.y_m] - e.start)),
                yaw_error_deg=abs((pick.yaw_deg - e.yaw + 180) % 360 - 180),
            )
    return row


def run(split):
    seeds, scales = SPLITS[split]
    variants = [("mug", scale) for scale in scales] + [(label, 1.) for label in CONTROLS]
    result = []
    for label, scale in variants:
        e = make_scene(label, scale)
        with mj.Renderer(e.m, PIXELS, PIXELS) as renderer:
            for seed in seeds:
                e.reset(seed)
                qpos = e.d.joint("cube_free").qpos
                if label == "empty":
                    qpos[1] = -.35
                if scale != 1.:
                    qpos[2] *= scale
                mj.mj_forward(e.m, e.d)
                _, depth = capture(e, renderer)
                result.append(evaluate(depth, e, label, scale, seed))
    return dict(camera=CAMERA_RECORD, split=split, rows=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=SPLITS)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = run(args.split)
    write_json(args.out / "camera.json", result["camera"])
    write_json(args.out / (args.split + ".json"), result["rows"])


if __name__ == "__main__":
    main()
