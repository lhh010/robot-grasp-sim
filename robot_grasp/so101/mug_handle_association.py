"""SO-101 depth-only handle association audit. It never commands the arm."""
import argparse
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np

from robot_grasp.robots import robot_bench as bench
from robot_grasp.robots.continuous_transfer import write_json
from robot_grasp.so101.mug_depth_gate import estimate_open_mug, make_scene
from robot_grasp.so101.mug_rgbd_planning import CAMERA_RECORD, ORIGIN, PIXELS, NoEstimate, backproject, capture

DEPTH_STEP = .008  # local depth continuity across adjacent rays, not total drop
ENVELOPE = 45.


@dataclass(frozen=True)
class RimObservation:
    xy_m: tuple[float, float]
    radius_m: float
    yaw_deg: float | None
    reason: str | None


def connected_from(seed, mask, depth, max_step=DEPTH_STEP):
    """Depth-coherent four-neighbor flood, never crossing missing samples."""
    if not mask[seed]:
        raise ValueError("seed not in foreground")
    rows, cols = mask.shape
    reached = np.zeros_like(mask)
    reached[seed] = True
    queue = deque([seed])
    while queue:
        r, c = queue.popleft()
        for i, j in ((r-1, c), (r+1, c), (r, c-1), (r, c+1)):
            if (0 <= i < rows and 0 <= j < cols and mask[i, j] and not reached[i, j]
                    and abs(depth[i, j] - depth[r, c]) <= max_step):
                reached[i, j] = True
                queue.append((i, j))
    return reached


def estimate_associated(depth, *, world_xyz=None, diagnostics=None):
    """Keep rim and XY evidence when there is not enough evidence for yaw."""
    depth = np.asarray(depth)
    if depth.shape != (PIXELS, PIXELS):
        raise ValueError("wrong depth resolution")
    if world_xyz is not None and np.shape(world_xyz) != (*depth.shape, 3):
        raise ValueError("wrong world point array shape")
    z = ORIGIN[2] - depth if world_xyz is None else world_xyz[...,2]
    mask = np.isfinite(depth) & np.isfinite(z) & (z > .004) & (z < .085)
    r, c = np.nonzero(mask)
    if len(r) < 350:
        raise NoEstimate("foreground area")
    xy = backproject(c, r, depth[r, c]) if world_xyz is None else world_xyz[r,c,:2]
    heights = z[r, c]
    top_idx = np.flatnonzero(heights >= np.quantile(heights, .99) - .0015)
    if len(top_idx) < 50:
        raise NoEstimate("rim evidence")
    top = xy[top_idx]
    center = (np.quantile(top, .05, axis=0) + np.quantile(top, .95, axis=0)) / 2
    radii = np.linalg.norm(top - center, axis=1)
    radius = float(np.median(radii))
    if diagnostics is not None:
        diagnostics['rim_radius_mm'] = 1000*radius
    if not .010 <= radius <= .023:
        raise NoEstimate("rim radius")
    ring_idx = top_idx[(radii > .8 * radius) & (radii < 1.2 * radius)]
    offsets = xy - center
    angle = np.arctan2(offsets[ring_idx, 1], offsets[ring_idx, 0])
    sectors = np.floor((angle + np.pi) * 6 / np.pi).astype(int) % 12
    if len(np.unique(sectors)) < 10:
        raise NoEstimate("rim coverage")
    dist = np.linalg.norm(offsets, axis=1)
    if diagnostics is not None:
        diagnostics['far_all'] = int((dist > 1.55*radius).sum())
    inside = heights[dist < .50 * radius]
    if len(inside) < 30 or np.median(inside) >= np.median(np.sort(heights)[-50:]) - .55 * radius:
        raise NoEstimate("insufficient measured cavity")
    if np.mean(inside < np.max(heights) - .55 * radius) < .90:
        raise NoEstimate("obstructed cavity")
    position = tuple(map(float, center))
    # Sample up to one seed per angular sector. A component is allowed to
    # vote for a handle only if it contains at least half of the rim seeds.
    membership = np.zeros_like(mask)
    best = None
    best_count = 0
    for sector in np.unique(sectors):
        members = ring_idx[sectors == sector]
        k = members[len(members) // 2]
        p = (r[k], c[k])
        if membership[p]:
            continue
        component = connected_from(p, mask, depth, max_step=DEPTH_STEP)
        membership |= component
        count = int(component[r[ring_idx], c[ring_idx]].sum())
        if count > best_count:
            best, best_count = component, count
    if diagnostics is not None:
        diagnostics['rim_member_fraction'] = best_count/len(ring_idx)
    if best_count * 2 < len(ring_idx):
        return RimObservation(position, radius, None, "no coherent rim component")
    br, bc = np.nonzero(best)
    if min(br.min(), bc.min()) < 2 or max(br.max(), bc.max()) >= PIXELS - 2:
        return RimObservation(position, radius, None, "rim component truncated")
    outer = offsets[best[r, c] & (dist > 1.55 * radius)]
    if diagnostics is not None:
        diagnostics['far_linked'] = len(outer)
        diagnostics['max_linked_radius_mm'] = float(1000*dist[best[r,c]].max())
    if len(outer) < 30:
        return RimObservation(position, radius, None, "no rim-linked handle")
    tip = np.mean(outer, axis=0)
    # Reject two competing protrusions instead of averaging their angles.
    tip_norm = np.linalg.norm(tip)
    if tip_norm < 1.5 * radius or np.mean(outer @ tip / (np.linalg.norm(outer, axis=1)*tip_norm) > .94) < .85:
        return RimObservation(position, radius, None, "ambiguous rim-linked direction")
    yaw = float(np.rad2deg(np.arctan2(tip[1], tip[0])))
    if abs(yaw) > ENVELOPE:
        return RimObservation(position, radius, None, "handle outside planning envelope")
    return RimObservation(position, radius, yaw, None)


# Camera scene fixtures below are evaluation inputs, not estimator inputs.
@dataclass(frozen=True)
class Case:
    name: str
    handle: bool = True
    handle_shape: tuple[float, float, float] = (1., 1., 1.)
    neighbor: tuple[float, float, float, float, float] | None = None
    missing: str | None = None


DEV = (
    Case("clear"), Case("bare", False),
    Case("detached", False, neighbor=(0, .037, .006, .0045, .012)),
    Case("competing", neighbor=(-64, .037, .006, .0045, .012)),
    Case("seam", missing="seam"),
)
HOLDOUT = (
    Case("clear"), Case("bare", False),
    Case("detached", False, neighbor=(18, .040, .007, .004, .013)),
    Case("competing", neighbor=(-72, .040, .007, .005, .012)),
    Case("projected_edge", neighbor=(68, .026, .006, .004, .012)),
    Case("compact_handle", handle_shape=(.82, .86, .90)),
    Case("wide_flat_handle", handle_shape=(1.24, .73, 1.07)),
    Case("random_missing", missing="random"),
    Case("seam", missing="seam"),
    Case("occluder", neighbor=(0, .029, .007, .009, .006)),
)
SPLITS = {"development": (range(5230100, 5230106), DEV),
          "holdout": (range(5250100, 5250112), HOLDOUT)}


def make_fixture(case):
    configure, robot_spec = bench.configure, bench.robot_spec

    def configure_shape(spec, variant, *, single, scale=1.):
        result = configure(spec, variant, single=single, scale=scale)
        length, height, thickness = case.handle_shape
        for i in range(10):
            g = spec.geom(f"mug_handle_{i}")
            g.fromto[0::3] = .016 + (g.fromto[0::3] - .016) * length
            g.fromto[2::3] *= height
            g.size[0] *= thickness
        return result

    def with_neighbor(arm):
        spec = robot_spec(arm)
        _, _, half_x, half_y, half_z = case.neighbor
        body = spec.worldbody.add_body(name="neighbor", mocap=True, pos=[-.5,-.5,half_z])
        body.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[half_x,half_y,half_z], rgba=[.8,.12,.15,1])
        return spec

    with patch.object(bench, "configure", configure_shape), patch.object(
        bench, "robot_spec", with_neighbor if case.neighbor else robot_spec
    ):
        return make_scene("mug" if case.handle else "open_no_handle")


def frame(case, seed, e, renderer):
    e.reset(seed)
    theta = np.deg2rad(e.yaw)
    if case.neighbor:
        angle, distance, _, _, half_z = case.neighbor
        angle = theta + np.deg2rad(angle)
        rad = np.array([np.cos(angle), np.sin(angle)])
        i = e.m.body("neighbor").mocapid[0]
        bottom = .036 if case.name == "occluder" else 0.
        e.d.mocap_pos[i] = [*(e.start + distance * rad), half_z + bottom]
        e.d.mocap_quat[i] = [np.cos(angle/2), 0, 0, np.sin(angle/2)]
        mj.mj_forward(e.m, e.d)
    _, depth = capture(e, renderer)
    if case.missing == "seam":
        r, c = np.nonzero(ORIGIN[2] - depth > .004)
        xy = backproject(c, r, depth[r,c]) - e.start
        radial = xy @ np.array([np.cos(theta), np.sin(theta)])
        tangent = xy @ np.array([-np.sin(theta), np.cos(theta)])
        missing = (np.abs(radial - .022) < .0018) & (np.abs(tangent) < .009)
        depth[r[missing], c[missing]] = np.nan
    elif case.missing == "random":
        rng = np.random.default_rng([seed, 34])
        depth[(ORIGIN[2] - depth > .004) & (rng.random(depth.shape) < .12)] = np.nan
    return depth


def score(xy, yaw, reason, e, case):
    return dict(
        xy_m=xy, yaw_deg=yaw, reason=reason,
        xy_error_mm=None if xy is None else float(1000*np.linalg.norm(xy-e.start)),
        yaw_error_deg=None if yaw is None or not case.handle else abs((yaw-e.yaw+180)%360-180),
    )


def compare(depth, e, case):
    try:
        p = estimate_open_mug(depth)
        baseline = score((p.x_m,p.y_m),p.yaw_deg,None,e,case)
    except NoEstimate as exc:
        baseline = score(None,None,str(exc),e,case)
    try:
        p = estimate_associated(depth)
        candidate = score(p.xy_m,p.yaw_deg,p.reason,e,case)
    except NoEstimate as exc:
        candidate = score(None,None,str(exc),e,case)
    return dict(v033=baseline, associated=candidate)


def run(split):
    seeds, cases = SPLITS[split]
    for case in cases:
        e = make_fixture(case)
        with mj.Renderer(e.m,PIXELS,PIXELS) as renderer:
            for seed in seeds:
                depth = frame(case,seed,e,renderer)
                yield dict(case=case.name,seed=seed,handle_present=case.handle,truth_xy_m=e.start.tolist(),
                           truth_yaw_deg=e.yaw if case.handle else None, **compare(depth,e,case))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    write_json(args.out / (args.split+".json"), list(run(args.split)))
    write_json(args.out / (args.split+"_protocol.json"),
               dict(camera=CAMERA_RECORD,depth_step_m=DEPTH_STEP,cases=[asdict(c) for c in SPLITS[args.split][1]]))


if __name__ == "__main__":
    main()
