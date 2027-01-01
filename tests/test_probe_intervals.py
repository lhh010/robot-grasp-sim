from itertools import product
from math import copysign, cos, radians, sin
import unittest

from robot_grasp.so101.probe_intervals import calibrate


CENTER = (8, -8)
# Unequal spans, with all four faces on the final 0.375 mm command grid.
PLATE = ((-34.75, -37.25), (37.25, 34.375))


def loaded(x, y):
    return PLATE[0][0] <= x <= PLATE[1][0] and PLATE[0][1] <= y <= PLATE[1][1]


def skewed(x, y):
    # Opposite half-mm errors at axial and corner probes. Adjacent on/off
    # observations at a corner appear in reverse order, despite valid loads.
    on = loaded(x, y)
    direction = 1 if on and min(abs(x), abs(y)) > 20 else -1
    return x + direction*copysign(.5, x), y + direction*copysign(.5, y), 100.*on


class ProbeIntervalTests(unittest.TestCase):
    def test_pool_recovers_all_sides_despite_reversed_observations(self):
        pooled = calibrate(CENTER, skewed)
        single = calibrate(CENTER, skewed, pool=False)
        for side, sign in enumerate((-1, 1)):
            for axis in (0, 1):
                edge = PLATE[side][axis]
                self.assertAlmostEqual(sign*(edge - pooled[side][axis]), .15)
                self.assertAlmostEqual(sign*(edge - single[side][axis]), 1.15)

    def test_previous_loaded_midpoint_can_outrank_last_probe(self):
        def read(x, y):
            # The right axis hits 36.5 mm before the final 37.25 mm.
            # Only the former has an outward position error.
            return x + (.5 if x == 36.5 else -.5), y, 100.*loaded(x, y)

        self.assertAlmostEqual(calibrate(CENTER, read)[1][0], 36.5 + .5 - .65)
        self.assertAlmostEqual(calibrate(CENTER, read, pool=False)[1][0], 37.25 - .5 - .65)

    def test_common_bias_does_not_shrink_the_error_budget(self):
        for dx, dy in product((-.5, .5), repeat=2):
            def read(x, y):
                return x + dx, y + dy, 100.*loaded(x, y)

            pooled = calibrate(CENTER, read)
            self.assertEqual(pooled, calibrate(CENTER, read, pool=False))
            for side, sign in enumerate((-1, 1)):
                for axis, bias in enumerate((dx, dy)):
                    expected = PLATE[side][axis] + bias - sign*.65
                    self.assertAlmostEqual(pooled[side][axis], expected)

    def test_unloaded_corner_cannot_expand_the_other_axis(self):
        def read(x, y):
            # Beyond the top face, the x reading is still near the right edge.
            # Its large positive error must not contribute to the right bound.
            bias = .5 if y > PLATE[1][1] else 0.
            return x + bias, y, 100.*loaded(x, y)

        self.assertAlmostEqual(calibrate(CENTER, read)[1][0], PLATE[1][0] - .65)

    def test_single_flip_cannot_contribute_unconfirmed_evidence(self):
        expected = calibrate(CENTER, skewed)
        self.assertIsNotNone(expected)
        for fault in [None, *range(88)]:
            visits = []

            def read(x, y):
                u, v, g = skewed(x, y)
                flip = len(visits) == fault
                visits.append((x, y))
                return u, v, 100. - g if flip else g

            self.assertEqual(calibrate(CENTER, read), expected, fault)
            self.assertEqual(len(set(visits)), 44)
            self.assertEqual(len(visits), 88 if fault is None else 89)

    def test_both_modes_reject_bad_corner_even_after_valid_axes(self):
        for pool, failure in product((True, False), ('missing', 'position', 'load')):
            def read(x, y):
                if (x, y) != PLATE[1]:
                    return skewed(x, y)
                if failure == 'position':
                    return x, y + .651, 100.
                if failure == 'load':
                    return x, y, 0.
                return None

            self.assertIsNone(calibrate(CENTER, read, pool=pool), (pool, failure))

    def test_rotated_plate_with_inconsistent_corners_is_rejected(self):
        for angle in (-5, 5):
            c, s = cos(radians(angle)), sin(radians(angle))
            points = set()

            def read(x, y):
                points.add((x, y))
                inside = max(abs(c*x + s*y), abs(c*y - s*x)) <= 36
                return x, y, 100.*inside

            self.assertIsNone(calibrate(CENTER, read))
            self.assertGreater(len(points), 32)  # Axial brackets alone would pass.
