"""Offline paired RGB-D experiment and replay."""
from robot_grasp.paths import DATA_DIR
import argparse
import base64
import json
import struct
import zlib

import mujoco as mj
import numpy as np

from robot_grasp.vision.rgbd import (HEIGHT, WIDTH, CAMERA, SHAPES, NoDetection, infer, load_model, project)
from robot_grasp.vision.vision_env import VisionCell, capture
from robot_grasp.tactile.sensor_lab import check

MODES = ("truth", "rgbd", "shifted")


def png(pixels):
    def chunk(tag, data):
        return (struct.pack(">I", len(data))+tag+data+
                struct.pack(">I", zlib.crc32(tag+data)))
    h, w = pixels.shape[:2]
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = b"".join(b"\0"+line.tobytes() for line in pixels)
    data = (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", ihdr)
            +chunk(b"IDAT", zlib.compress(raw))+chunk(b"IEND", b""))
    return base64.b64encode(data).decode("ascii")


def thumbnails(rgb, depth):
    color = rgb[::2,::2]//8*8
    h = (CAMERA[2]-depth[::2,::2])*1000
    level = np.clip(np.nan_to_num(h).round()/45, 0, 1)
    depth_color = np.stack([16+48*level, 30+197*level, 50+145*level], axis=-1)
    depth_color[np.isnan(h)] = 0
    return color, depth_color.astype(np.uint8)


def preview(rgb, depth):
    return [png(p) for p in thumbnails(rgb, depth)]


def measure(t, p):
    return dict(correct=p.shape == t.shape, xy_mm=round(float(np.hypot(p.x-t.x,p.y-t.y)*1000), 4),
                top_mm=round(abs(t.top-p.top)*1000, 4),
                yaw_deg=round(abs((p.yaw-t.yaw+90)%180-90), 4))


def run_case(env, renderer, weights, seed, hard, mode, images=None):
    env.setup(seed, hard, shifted=mode=="shifted")
    if mode == "truth":
        pose = env.truth()
    else:
        frame = capture(renderer, env, seed)
        if images is not None:
            images[mode] = preview(*frame)
        try:
            pose = infer(*frame, weights)
        except NoDetection as exc:
            return dict(success=False, reason=str(exc), pose=None)
    env.command(pose)
    truth = env.truth()  # evaluation only, after the command has been fixed
    try:
        list(env.run())
    except RuntimeError as exc:
        if "IK did not converge" not in str(exc):
            raise
        return dict(success=False, reason="IK", pose=pose.record(), **measure(truth,pose))
    score = env.score
    reason = ("pass" if score["success"] else "damage" if score["broken"] else
              "slip" if score["lost"] else "placement")
    return dict(pose=pose.record(), reason=reason, **measure(truth,pose),
                **{k:v for k,v in score.items() if k not in ("trace", "policy", "task")})


def compare(seed, n):
    weights = load_model()
    check(seed, 3*n)
    start = int(weights["seed"])
    if seed < start+int(weights["count"]) and seed+3*n > start:
        raise ValueError("Overlap with shape training")
    rows, frames = [], {}
    for j, shape in enumerate(SHAPES):
        env = VisionCell(shape)
        with mj.Renderer(env.m, HEIGHT, WIDTH) as renderer:
            for i in range(n):
                sample = seed+j*n+i
                images = {}
                row = dict(seed=sample, shape=shape, hard=i%2==0)
                for mode in MODES:
                    row[mode] = run_case(env, renderer, weights, sample, row["hard"], mode, images)
                rows.append(row)
                frames[str(sample)] = images
                print(shape, sample, *(row[k]["reason"] for k in MODES), flush=True)
    (DATA_DIR / "vision_results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for flag in ("compare", "headless", "smoke"):
        modes.add_argument("--"+flag, action="store_true")
    parser.add_argument("--seed", type=int, default=81000)
    parser.add_argument("--per-shape", type=int, default=16)
    parser.add_argument("--shape", choices=SHAPES, default="round")
    parser.add_argument("--mode", choices=MODES, default="rgbd")
    parser.add_argument("--hard", action="store_true")
    a = parser.parse_args()
    if a.seed < 0 or a.per_shape < 1:
        parser.error("Invalid seed or sample count")
    if a.compare:
        from robot_grasp.vision.vision_report import render
        render(*compare(a.seed, a.per_shape))
    elif a.headless:
        env = VisionCell(a.shape)
        if a.mode == "truth":
            print(run_case(env, None, None, a.seed, a.hard, a.mode))
        else:
            with mj.Renderer(env.m, HEIGHT, WIDTH) as renderer:
                print(run_case(env, renderer, load_model(), a.seed, a.hard, a.mode))
    else:
        from robot_grasp.core.lab_view import show
        show(a.mode, a.seed, .55, a.smoke, a.hard, elastic=True, vision=a.shape)


if __name__ == "__main__":
    main()
