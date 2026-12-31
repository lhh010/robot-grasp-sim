import math
import unittest

from experiments.tactile_late_zero.portable import compare


class PortableTests(unittest.TestCase):
    def test_one_adjacent_value_only(self):
        def record(x):
            return [{"scores": {"drift": {"allowance": x}}}]
        x = 0.01
        y = math.nextafter(x, 0.)
        self.assertEqual(compare(record(x), record(x)), 0)
        self.assertEqual(compare(record(y), record(x)), 1)
        for bad in (math.nextafter(y, 0.), float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                compare(record(bad), record(x))
        with self.assertRaises(ValueError):
            compare({"cutoff": y}, {"cutoff": x})
        with self.assertRaises(ValueError):
            compare([True], [1])
