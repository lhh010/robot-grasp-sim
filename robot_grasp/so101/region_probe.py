"""Independent depth and local scale samples from a 100 g calibration sphere."""

import mujoco as mj
import numpy as np

from robot_grasp.so101 import edge_independent, scale_region_sensor as sensor
from robot_grasp.vision import novel_depth_proposals as vision

STEPS = 50


class Probe:
    """Place the sphere on the bare desk. Commands are in mm from the camera axis."""

    def __enter__(self):
        x, y, z = vision.CAM
        size = vision.PIXELS
        self.model = mj.MjModel.from_xml_string(f"""
            <mujoco>
              <visual><global offwidth="{size}" offheight="{size}"/></visual>
              <worldbody>
                <geom name="desk" type="box" pos="{x} {y} -.035" size=".49 .43 .035"/>
                <camera name="overhead" pos="{x} {y} {z}" fovy="{vision.FOV}"/>
                <body><freejoint/><geom type="sphere" size=".01" mass=".1"/></body>
              </worldbody>
            </mujoco>""")
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, height=size, width=size)
        self.renderer.enable_depth_rendering()
        return self

    def __exit__(self, *exc):
        self.renderer.close()

    def measure(self, x_mm, y_mm):
        point = [float(x_mm), float(y_mm)]
        if not np.isfinite(point).all():
            raise ValueError("invalid probe position")
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[:2] = vision.CAM[:2] + np.asarray(point) / 1000
        d.qpos[2] = .011
        mj.mj_step(m, d, nstep=250)
        desk = m.geom("desk").id
        contacts = []
        for _ in range(STEPS):
            mj.mj_step(m, d)
            contacts.append(sensor.desk_contacts(m, d, desk))
        self.renderer.update_scene(d, camera="overhead")
        return dict(point=point, contacts=contacts,
                    frame=edge_independent.encode(self.renderer.render()))


def center_mm(depth):
    """Fit the visible sphere in 3D, avoiding a view-dependent silhouette bias."""
    if (depth.shape != (vision.PIXELS, vision.PIXELS) or
            not np.isfinite(depth).all() or np.any(depth <= 0)):
        raise ValueError("invalid probe frame")
    v, u = np.nonzero(vision.CAM[2] - depth > .005)
    if (len(u) < 50 or min(u.min(), v.min()) < 2 or
            max(u.max(), v.max()) >= vision.PIXELS - 2):
        raise ValueError("probe not visible")
    d = depth[v, u].astype(float)
    xy = vision.world_xy(u - vision.ROI, v - vision.ROI, d)
    xyz = 1000 * np.c_[xy - vision.CAM[:2], vision.CAM[2] - d]
    # Subtract the mean equation to eliminate the constant in |p - c|² = r².
    squared = np.sum(xyz**2, axis=1)
    center, _, rank, _ = np.linalg.lstsq(2 * (xyz - xyz.mean(axis=0)),
                                         squared - squared.mean(), rcond=None)
    radii = np.linalg.norm(xyz - center, axis=1)
    if rank != 3 or abs(center[2] - 10) > .5 or np.max(np.abs(radii - 10)) > .5:
        raise ValueError("inconsistent probe surface")
    # Suppress sub-nanometre LAPACK variation in archived replay coordinates.
    return round(float(center[0]), 7), round(float(center[1]), 7)


def observe(row):
    """Reconstruct only the measured (x mm, y mm, local g), ignoring the command."""
    if not isinstance(row, dict) or not isinstance(row.get("frame"), str):
        raise ValueError("incomplete probe record")
    contacts = np.asarray(row.get("contacts"))
    # Exactly one resting sphere contact per solve, including outside the scale.
    if (contacts.shape != (STEPS, 1, 3) or contacts.dtype.kind not in "iuf" or
            not np.isfinite(contacts).all() or np.any(contacts[:, 0, 2] <= 0)):
        raise ValueError("invalid probe contacts")
    x, y = center_mm(edge_independent.decode(row["frame"]))
    local, _ = sensor.region_trace(row["contacts"])
    return x, y, float(np.mean(local))
