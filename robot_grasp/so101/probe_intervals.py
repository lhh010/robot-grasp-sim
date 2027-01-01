"""Axis-aligned probe calibration with bounded localization error, in camera mm."""
from itertools import product

import numpy as np

from robot_grasp.so101 import region_calibration as old

ERROR_MM = .50 + .15  # Localization perturbation plus sphere fitting allowance.


def _query(point, read):
    """Require two agreeing loads at one position. Repeats don't reduce XY error."""
    votes = []
    for _ in range(3):
        sample = old._vector(read(*point), (3,))
        if sample is None or np.any(np.abs(sample[:2] - point) > ERROR_MM + 1e-12):
            return None
        load = sample[2]
        if load < 20 or load > 80:
            votes.append(bool(load > 80))
            if votes.count(votes[-1]) == 2:
                return sample[:2], votes[-1]
    return None


def calibrate(center_mm, read, *, pool=True, half_mm=old.HALF_MM):
    """Return a conservative rectangle or None. Only use on a stationary bare plate.

    For each face, work in outward coordinates. A loaded point witnesses that
    the edge is at least its observed position minus the error bound. An unloaded
    point constrains just the axis we stepped along from a loaded point.
    """
    # The nominal half-width only sets the search brackets, never the output.
    half = old._vector(half_mm, ())
    if half is None or half <= old.RANGE_MM:
        return None
    center = old._vector(center_mm, (2,))
    if center is None:
        return None
    # Rows represent lower/upper faces; columns are x/y. Use signed distances
    # from the camera, so that a larger number is always farther out.
    signs = np.array([[-1.], [1.]])
    lower = np.full((2, 2), -np.inf)
    upper = np.full((2, 2), np.inf)
    axial = np.empty((2, 2))
    on, off = np.empty((2, 2)), np.empty((2, 2))

    def measure(point, side, axis, *, corner=False):
        answer = _query(point, read)
        if answer is None:
            return None
        xy, loaded = answer
        if loaded:
            if not corner:
                axial[side, axis] = signs[side, 0] * xy[axis] - ERROR_MM
            np.maximum(lower, signs * xy - ERROR_MM, out=lower)
        else:
            limit = signs[side, 0] * xy[axis] + ERROR_MM
            upper[side, axis] = min(upper[side, axis], limit)
        return loaded

    for axis, side in product(range(2), repeat=2):
        sign = signs[side, 0]
        a, b = center.copy(), center.copy()
        a[axis] += sign * (half - old.RANGE_MM)
        b[axis] += sign * (half + old.RANGE_MM)
        if measure(a, side, axis) is not True or measure(b, side, axis) is not False:
            return None
        for _ in range(6):
            mid = (a + b) / 2
            loaded = measure(mid, side, axis)
            if loaded is None:
                return None
            if loaded:
                a = mid
            else:
                b = mid
        on[side, axis], off[side, axis] = a[axis], b[axis]

    for sx, sy in product(range(2), repeat=2):
        x, y = on[sx, 0], on[sy, 1]
        if (measure(np.array([x, y]), sx, 0, corner=True) is not True or
                measure(np.array([off[sx, 0], y]), sx, 0, corner=True) is not False or
                measure(np.array([x, off[sy, 1]]), sy, 1, corner=True) is not False):
            return None

    if np.any(lower >= upper):
        return None
    bounds = signs * (lower if pool else axial)
    if not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        return None
    return tuple(map(tuple, bounds.tolist()))
