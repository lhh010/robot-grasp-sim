import unittest
from itertools import product
from math import inf, nan

from robot_grasp.so101.region_calibration import calibrate, screen


# Neither the true centre nor the exact plate dimensions are supplied to calibrate.
PLATE = ((-34.625, -38.5), (37.5, 33.25))


def probe(x, y):
    (left, bottom), (right, top) = PLATE
    return x, y, 100. if left <= x <= right and bottom <= y <= top else 0.


class RegionCalibrationTests(unittest.TestCase):
    def test_all_four_edges_located_from_stale_centres(self):
        for center in product((-8, 8), repeat=2):
            with self.subTest(center=center):
                region = calibrate(center, probe)
                for side, sign in enumerate((1, -1)):
                    for axis in range(2):
                        inset = sign * (region[side][axis] - PLATE[side][axis])
                        self.assertGreaterEqual(inset, .35 - 1e-9)
                        self.assertLessEqual(inset, .35 + 24/64 + 1e-9)

    def test_uses_observed_coordinates_instead_of_commands(self):
        def read(x, y):
            return x + .2, y - .2, probe(x, y)[2]

        reference = calibrate((2, -2), probe)
        shifted = calibrate((2, -2), read)
        for side in range(2):
            self.assertAlmostEqual(shifted[side][0], reference[side][0] + .2)
            self.assertAlmostEqual(shifted[side][1], reference[side][1] - .2)

    def test_every_single_inverted_load_is_corrected(self):
        center = (8, -8)
        expected = calibrate(center, probe)
        self.assertIsNotNone(expected)
        for fault in [None, *range(88)]:
            reads = []

            def read(x, y):
                _, _, g = probe(x, y)
                invert = len(reads) == fault
                reads.append((x, y))
                return x, y, 100. - g if invert else g

            self.assertEqual(calibrate(center, read), expected)
            self.assertEqual(len(set(reads)), 44)
            self.assertEqual(len(reads), 88 if fault is None else 89)

    def test_corner_disagreement_invalidates_whole_plate(self):
        for sx, sy in product((-1, 1), repeat=2):
            for failed_state in (0., 100.):
                def read(x, y):
                    _, _, g = probe(x, y)
                    if sx*x > 20 and sy*y > 20 and g == failed_state:
                        g = 100. - g
                    return x, y, g

                self.assertIsNone(calibrate((8, 8), read))

    def test_no_transition_or_out_of_range(self):
        for g in (0., 100.):
            self.assertIsNone(calibrate((0, 0), lambda x, y: (x, y, g)))
        self.assertIsNone(calibrate((18, 0), probe))

    def test_invalid_measurements_and_ambiguous_loads(self):
        for bad in (None, (nan, 0., 100.), (0., inf, 100.), (0., 0., nan)):
            self.assertIsNone(calibrate((0, 0), lambda x, y: bad))
        for low, high in ((20., 100.), (0., 80.)):
            def read(x, y):
                return x, y, high if probe(x, y)[2] else low

            self.assertIsNone(calibrate((0, 0), read))

    def test_visual_margin_is_inclusive_on_each_edge(self):
        bounds = [[-33.875, -37.75], [36.75, 32.5]]
        for vote in (True, False, None):
            self.assertIs(screen(vote, bounds, PLATE), vote)
        for side, axis in product(range(2), repeat=2):
            outside = [row[:] for row in bounds]
            outside[side][axis] += .001 if side else -.001
            self.assertIsNone(screen(True, outside, PLATE))

    def test_missing_or_invalid_rectangle_abstains(self):
        valid = ((-10., -10.), (10., 10.))
        for bad in (None, ((nan, 0.), (1., 1.)), ((1., 0.), (-1., 1.))):
            self.assertIsNone(screen(True, bad, PLATE))
            self.assertIsNone(screen(True, valid, bad))
