"""Offline screen for a stationary target on a clear, axis-aligned 96 mm plate."""
import numpy as np

from robot_grasp.so101 import plate_readout, probe_intervals, region_calibration, region_guard

WIDTH_MM = 96
# Each measured edge can fall inward by the last bracket and twice the XY error.
LAST_BRACKET_MM = 2 * region_calibration.RANGE_MM / 64
MIN_SPAN_MM = WIDTH_MM - 2 * (LAST_BRACKET_MM + 2 * probe_intervals.ERROR_MM)


def calibrate(center_mm, read):
    """Measure the active plate before placement. Reject a disconnected perimeter."""
    region = probe_intervals.calibrate(center_mm, read, half_mm=WIDTH_MM / 2)
    if region is None or np.any(np.subtract(region[1], region[0]) < MIN_SPAN_MM):
        return None
    return region


def decide(depth, packets, calib, deadline, region_mm):
    """Return True, False or None using only the measured region, depth and ADC data."""
    if region_mm is None:
        return None
    vote = plate_readout.decide(packets, calib, deadline)
    return region_guard.decide(depth, vote["light"], region_mm)
