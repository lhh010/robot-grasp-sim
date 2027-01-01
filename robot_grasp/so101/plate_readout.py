"""Offline voting for two interleaved ADC lanes on one calibrated plate."""
from math import isfinite

import numpy as np

from robot_grasp.so101 import table_scale

MAX_DELTA_G = 4.


def decide(packets, calib, deadline):
    """Reduce ten conversions to one vote per packet and check both lanes.

    Each (step, arrival, readings) contains five alternating pairs sharing the
    same load and calibration. Agreement cannot detect a shared load bias.
    """
    invalid = dict(n=0, raw=None, estimate=None, light=None, reason="malformed",
                   lanes_g=[None, None])
    window = {}
    try:
        calib = np.asarray(calib)
        if (not isfinite(deadline) or calib.shape != (3,) or calib.dtype.kind not in "iuf"
                or not np.isfinite(calib).all()):
            return invalid
        for step, arrival, readings in packets:
            if not isfinite(step) or not isfinite(arrival) or arrival < step:
                return invalid
            if not (200 < step <= 700 and arrival <= deadline):
                continue
            row = np.asarray(readings)
            if (step % 10 or step in window or row.shape != (10,)
                    or row.dtype.kind not in "iuf" or not np.isfinite(row).all()):
                return invalid
            window[step] = (arrival, row)
    except (TypeError, ValueError, OverflowError):
        return invalid

    samples = np.asarray([row for _, row in window.values()]).reshape(-1, 10)

    def vote(columns):
        means = samples[:, columns].mean(axis=1, dtype=float)
        reduced = [(step, window[step][0], value)
                   for step, value in zip(window, means, strict=True)]
        return table_scale.decide(reduced, calib.tolist(), deadline)

    try:
        with np.errstate(over="raise", invalid="raise"):
            result = vote(slice(None))
            result["lanes_g"] = [vote(slice(i, None, 2))["estimate"] for i in (0, 1)]
    except FloatingPointError:
        return invalid
    a, b = result["lanes_g"]
    if result["light"] is not None:
        if a is None or b is None:
            result.update(light=None, reason="lane_invalid")
        elif abs(a - b) > MAX_DELTA_G:
            result.update(light=None, reason="disagreement")
    return result
