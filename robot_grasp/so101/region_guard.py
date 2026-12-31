"""Apply the offline region screen to either calibration format. No actuator I/O."""
import numpy as np

from robot_grasp.so101 import region_calibration, scale_region
from robot_grasp.vision import novel_depth_proposals as vision


def fixed_rectangle(limits):
    """Convert alpha.79's outward distances (+x, -x, +y, -y) to camera-relative mm."""
    try:
        edges = np.asarray(limits, dtype=float)
    except (TypeError, ValueError):
        return None
    if edges.shape != (4,) or not np.isfinite(edges).all() or np.any(edges <= 0):
        return None
    right, left, top, bottom = edges
    return ((-left, -bottom), (right, top))


def decide(depth, local_light, region_mm):
    """Gate one local scale vote on the first raw depth frame. Never retry a failed scan."""
    if type(local_light) is not bool or region_mm is None:
        return None
    depth = np.asarray(depth)
    if depth.shape != (vision.PIXELS, vision.PIXELS) or depth.dtype.kind not in "fiu":
        return None
    box = scale_region.bounds(depth)
    if box is None:
        return None
    return region_calibration.screen(local_light, (box - vision.CAM[:2]) * 1000, region_mm)
