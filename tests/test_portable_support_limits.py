import math
import unittest

from experiments.support_limits.portable import compare


class TestPortableSupport(unittest.TestCase):
    def test_one_step_only(self):
        before = dict(errors=dict(cop_mm=1.,shift_mm=0.),vote=False)
        step = math.nextafter(1.,2.)
        after = dict(before,errors=dict(cop_mm=step,shift_mm=0.))
        self.assertEqual(compare([after],[before]),1)
        for altered in (dict(after,vote=True),dict(before,errors=dict(cop_mm=math.nextafter(step,2.),shift_mm=0.))):
            with self.assertRaises(ValueError):
                compare([altered],[before])

    def test_missing_case(self):
        with self.assertRaises(ValueError):
            compare([], [dict(errors={})])
