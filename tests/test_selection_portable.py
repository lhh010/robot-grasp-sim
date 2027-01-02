import unittest

from experiments.isolated_selection.portable import compare


class PortableSelectionTests(unittest.TestCase):
    def test_roundoff_is_scoped(self):
        key = "modes/active/trace/1/candidates/0/xy_mm/0"
        self.assertEqual(compare(1.,1.+1e-13,key)[0],1)
        for path in ("modes/active/choice/tag","modes/rank/choice/gap_mm","loads_g/0/0"):
            with self.assertRaises(ValueError):
                compare(1.,1.+1e-13,path)
        for value in (float("nan"),1.+3e-13,True):
            with self.assertRaises(ValueError):
                compare(value,1.,key)
