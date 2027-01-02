import unittest

from robot_grasp.so101.portable_pusher_replay import compare


class PortablePusherTests(unittest.TestCase):
    def test_only_neighbor_roundoff(self):
        row = dict(neighbor_rotation_deg=40., target_rotation_deg=1.)
        expected = dict(cases=[row], passed=False)
        actual = dict(expected, cases=[dict(row, neighbor_rotation_deg=40.00000000000001)])
        self.assertEqual(compare(actual, expected)[0], 1)
        for change in (dict(neighbor_rotation_deg=40.000000000001),
                       dict(neighbor_rotation_deg=float("nan")),
                       dict(target_rotation_deg=1.000000000000001)):
            with self.assertRaises(ValueError):
                compare(dict(expected, cases=[dict(row, **change)]), expected)
        with self.assertRaises(ValueError):
            compare(dict(actual, passed=True), expected)
