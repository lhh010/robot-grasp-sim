import unittest

import numpy as np

from robot_grasp.so101 import edge_reset as e


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((320,320),.26)
        self.frame[130:190,130:190] = .23

    def test_small_silhouette_change(self):
        new = self.frame.copy()
        new[129,155:159] = .23
        new[155,155] = 0.
        image,reset = e.fuse([self.frame,new])
        self.assertEqual(reset,[False])
        self.assertEqual(image[155,155],.23)
        self.assertEqual(image[129,155],.23)

    def test_five_pixels_or_nonedge_requires_reset(self):
        for count,z in ((5,.26),(1,.22)):
            current = self.frame.copy()
            current[130,145:145+count] = z
            _,resets = e.fuse([self.frame,current])
            self.assertEqual(resets,[True])

    def test_persistent_invalid_region(self):
        f = self.frame.copy()
        f[147,159] = 0
        image,_ = e.fuse([f,f,f])
        self.assertIsNone(e.proposal(image))

    def test_move_and_disjoint(self):
        a,b = self.frame.copy(),self.frame.copy()
        b = np.roll(b,20,axis=1)
        self.assertEqual(e.fuse([a,b])[1],[True])
        a[::2] = 0
        b[1::2] = 0
        self.assertEqual(e.fuse([a,b])[1],[True])

    def test_cannot_replace_previous_success(self):
        with self.assertRaises(ValueError):
            e.recover(dict(input=dict(candidate={})))
