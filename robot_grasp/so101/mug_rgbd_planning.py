"""Known-mug SO-101 camera planning versus a noisy-fixture diagnostic."""
import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.robots import robot_bench as bench
from robot_grasp.robots.continuous_transfer import OUT, TARGET, context, infer, write_json
from robot_grasp.so101.mug_upright_gate import ObservedTrial, summarize

ORIGIN = (.39,-.12,.26)
CAMERA = "so101_mug_overhead"
FOV = 36.
PIXELS = 320
FOCAL = PIXELS/(2*np.tan(np.deg2rad(FOV/2)))
PRINCIPAL = (PIXELS-1)/2
DEV = tuple(range(5140100,5140106))
HOLDOUT = tuple(range(5170100,5170112))
CAMERA_RECORD = dict(frame="world vertical; optical axis -Z",position_m=ORIGIN,
                     fov_y_deg=FOV,focal_px=FOCAL,principal_px=PRINCIPAL,shape=(PIXELS,PIXELS))


@dataclass(frozen=True)
class PickEstimate:
    x_m: float
    y_m: float
    yaw_deg: float
    handle_pixels: int


class NoEstimate(ValueError):
    pass


def backproject(col, row, depth):
    return np.stack((ORIGIN[0]+(col-PRINCIPAL)*depth/FOCAL,
                     ORIGIN[1]+(PRINCIPAL-row)*depth/FOCAL),axis=-1)


def estimate_mug(depth):
    """Use only metric depth and camera calibration, assuming one known mug."""
    depth = np.asarray(depth)
    if depth.shape != (PIXELS,PIXELS):
        raise ValueError("wrong depth resolution")
    z = ORIGIN[2]-depth
    row,col = np.nonzero(np.isfinite(z)&(z>.004)&(z<.050))
    if len(row)<1000 or len(row)>8500:
        raise NoEstimate("foreground area")
    if min(row.min(),col.min())<2 or max(row.max(),col.max())>=PIXELS-2:
        raise NoEstimate("truncated foreground")
    xy = backproject(col,row,depth[row,col])
    center = np.median(xy,axis=0)
    # Remove the handle protrusion before estimating center again.
    radius = np.linalg.norm(xy-center,axis=1)
    core = xy[radius<=.024]
    if len(core)<1000:
        raise NoEstimate("incomplete mug silhouette")
    center = np.median(core,axis=0)
    offsets = xy-center
    outer = offsets[np.linalg.norm(offsets,axis=1)>.026]
    if len(outer)<40:
        raise NoEstimate("handle not located")
    tip = np.mean(outer,axis=0)
    if np.linalg.norm(tip)<.022:
        raise NoEstimate("ambiguous handle direction")
    yaw=float(np.rad2deg(np.arctan2(tip[1],tip[0])))
    # Already-known, calibrated fixture working envelope; do not extrapolate.
    if abs(yaw)>45:
        raise NoEstimate("handle direction outside benchmark envelope")
    return PickEstimate(float(center[0]),float(center[1]),yaw,len(outer))


class CameraTrial(ObservedTrial):
    def reset(self,*args,**kwargs):
        self.visual = False
        self.estimate = None
        super().reset(*args,**kwargs)

    def pick_pose(self):
        if not self.visual:
            return super().pick_pose()
        if self.estimate is None:
            raise NoEstimate("camera pose is not bound")
        e=self.estimate
        return (e.x_m,e.y_m), e.yaw_deg


def make_scene():
    make_spec=bench.robot_spec
    def spec_with_camera(arm):
        spec=make_spec(arm)
        spec.worldbody.add_camera(name=CAMERA, pos=ORIGIN, quat=[1,0,0,0], fovy=FOV)
        return spec
    with patch.object(bench,"robot_spec",new=spec_with_camera):
        return CameraTrial(TARGET,"mug")


def capture(e,renderer):
    qpos=e.d.qpos.copy()
    t=e.d.time
    renderer.update_scene(e.d,camera=CAMERA)
    rgb=renderer.render().copy()
    renderer.enable_depth_rendering()
    try:
        depth=renderer.render().copy()
    finally:
        renderer.disable_depth_rendering()
    if e.d.time!=t or not np.array_equal(e.d.qpos,qpos):
        raise RuntimeError("capturing an image advanced physics")
    return rgb,depth


def compare(e, renderer, actors, seed, frame_dir=None):
    rows=[]
    e.reset(seed)
    rgb,depth=capture(e,renderer)
    if frame_dir is not None:
        np.savez_compressed(frame_dir/f"{seed}.npz",rgb=rgb,depth_m=depth)
    try:
        estimator=estimate_mug(depth)
        abstained=None
    except NoEstimate as exc:
        estimator=None
        abstained=str(exc)
    for visual in (False,True):
        e.reset(seed)
        e.visual,e.estimate=visual,estimator
        mode="depth" if visual else "fixture_noisy"
        if visual and abstained is not None:
            rows.append(dict(seed=seed,source=mode,abstained=abstained,clean_upright=False))
            continue
        obs=e.observe()
        a=infer(context(TARGET,"mug",obs["pick_xy_m"],obs["yaw_deg"]),actors,"adapt_15")
        r=e.assay(a,"learned",0.)
        clean=bool(r["success"] and summarize(list(e.settle),e.released)["upright_bottom_supported"])
        # Ground truth is read here only to score the completed episode.
        err=float(1000*np.linalg.norm(np.asarray(obs["pick_xy_m"])-e.start))
        angle=abs((obs["yaw_deg"]-e.yaw+180)%360-180)
        rows.append(dict(r,source=mode,abstained=None,xy_used_m=obs["pick_xy_m"].tolist(),
            yaw_used_deg=float(obs["yaw_deg"]),xy_error_mm=err,yaw_abs_error_deg=float(angle),
            clean_upright=clean,visual_estimate=asdict(estimator) if visual else None))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("development","holdout"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--frames",action="store_true",help="save synchronized RGB and metric depth for each scene")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    frame_dir=args.out/(args.split+"_frames") if args.frames else None
    if frame_dir is not None:
        frame_dir.mkdir(exist_ok=True)
    e=make_scene()
    with np.load(OUT/"actors.npz",allow_pickle=False) as f:
        actors=dict(f)
    with mj.Renderer(e.m,PIXELS,PIXELS) as renderer:
        rows=[r for s in (DEV if args.split=="development" else HOLDOUT)
              for r in compare(e,renderer,actors,s,frame_dir)]
    write_json(args.out/"camera.json",CAMERA_RECORD)
    write_json(args.out/(args.split+".json"),rows)


if __name__=="__main__":
    main()
