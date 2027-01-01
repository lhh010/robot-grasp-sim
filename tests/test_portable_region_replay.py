import unittest

from robot_grasp.so101.portable_region_replay import compare


class PortableChecks(unittest.TestCase):
    def test_roundoff_is_local(self):
        ref = {"devices":{"9811000":[{"lines":[[0.,1.,36.]]}]}}
        new = {"devices":{"9811000":[{"lines":[[0.,1.,36.+1.5e-14]]}]}}
        self.assertEqual(compare(new,ref)[0],1)
        new["devices"]["9811000"][0]["lines"][0][2] += 1e-10
        with self.assertRaises(ValueError):
            compare(new,ref)

    def test_decisions_and_measurements_are_exact(self):
        for x,y in ((True,1), (None,False), ([],[0.]), (1.,1.+1e-15),
                    ({"a":1},{}), (float("inf"),float("inf"))):
            with self.assertRaises(ValueError):
                compare(x,y)
