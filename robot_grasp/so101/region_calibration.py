"""Locate a rectangular scale with a depth-visible probe, before target placement.

All coordinates are in camera-relative millimetres. The only sensor interface
is read(x, y) -> (observed x, observed y, local grams). No target is present.
"""
from itertools import product

import numpy as np

POSITION_MM = .35
CONTOUR_MM = .75
HALF_MM = 36.
RANGE_MM = 12.


def _vector(value, shape):
    try:
        data = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return data if data.shape == shape and np.isfinite(data).all() else None


def _query(point, read):
    """Repeat a stationary probe read. One inverted load can be outvoted."""
    votes = []
    for _ in range(3):
        sample = _vector(read(*point), (3,))
        if sample is None or np.max(np.abs(sample[:2] - point)) > POSITION_MM:
            return None
        g = sample[2]
        if g < 20 or g > 80:
            votes.append(bool(g > 80))
            if votes.count(votes[-1]) == 2:
                return sample[:2], votes[-1]
    return None


def _bracket(center, axis, sign, read):
    """Return the last on/off commands and the measured inner coordinate."""
    inside, outside = center.copy(), center.copy()
    inside[axis] += sign * (HALF_MM - RANGE_MM)
    outside[axis] += sign * (HALF_MM + RANGE_MM)
    first = _query(inside, read)
    last = _query(outside, read)
    if first is None or last is None or not first[1] or last[1]:
        return None
    measured = first[0]
    for _ in range(6):
        mid = (inside + outside) / 2
        result = _query(mid, read)
        if result is None:
            return None
        if result[1]:
            inside, measured = mid, result[0]
        else:
            outside = mid
    return inside[axis], outside[axis], measured[axis] - sign * POSITION_MM


def calibrate(center_mm, read):
    """Locate all four edges, rejecting inconsistent corners as a unit."""
    center = _vector(center_mm, (2,))
    if center is None:
        return None
    edges = {}
    for axis, side in product(range(2), repeat=2):
        edge = _bracket(center, axis, 2 * side - 1, read)
        if edge is None:
            return None
        edges[axis, side] = edge

    for sx, sy in product(range(2), repeat=2):
        x_in, x_out, _ = edges[0, sx]
        y_in, y_out, _ = edges[1, sy]
        for x, y, expected in ((x_in, y_in, True), (x_out, y_in, False), (x_in, y_out, False)):
            measured = _query(np.array([x, y]), read)
            if measured is None or measured[1] != expected:
                return None
    return tuple(tuple(float(edges[a, s][2]) for a in range(2)) for s in range(2))


def screen(light, bounds_mm, region_mm):
    """Preserve the local decision only when the entire silhouette fits."""
    box = _vector(bounds_mm, (2, 2))
    region = _vector(region_mm, (2, 2))
    if box is None or region is None or np.any(box[0] >= box[1]) or np.any(region[0] >= region[1]):
        return None
    if np.any(box[0] < region[0] + CONTOUR_MM) or np.any(box[1] > region[1] - CONTOUR_MM):
        return None
    return light
