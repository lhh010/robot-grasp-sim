import unittest

import numpy as np

from robot_grasp.so101 import depth_recovery as r


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((320,320),.26)
        self.depth[124:196,124:196] = .228

    def test_complementary_registered_samples(self):
        o = r.Observer("fusion")
        frames = [r.masked(self.depth,"strips",k,None) for k in range(2)]
        self.assertIsNone(o.observe(frames[0]))
        self.assertIsNotNone(o.observe(frames[1]))
        np.testing.assert_array_equal(self.depth[r.ROI],o.image[r.ROI])
        self.assertTrue(np.any(frames[0]==0))
        with self.assertRaises(RuntimeError):
            o.observe(self.depth)

    def test_persistent_invalid_inputs_rejected(self):
        obs = r.Observer("fusion")
        for v in (0.,np.nan,np.inf):
            f = self.depth.copy()
            f[155,155] = v
            self.assertIsNone(obs.observe(f))
        self.assertTrue(obs.finished)
        self.assertEqual(obs.history[-1]["missing"],1)

    def test_motion_does_not_fill_from_stale_frame(self):
        obs = r.Observer("fusion")
        current = np.roll(self.depth,22,axis=1)
        obs.observe(r.masked(self.depth,"motion",0,None))
        self.assertIsNone(obs.observe(r.masked(current,"motion",1,None)))
        self.assertTrue(obs.history[-1]["reset"])
        self.assertIsNotNone(obs.observe(current))
        np.testing.assert_array_equal(obs.image[r.ROI],current[r.ROI])

    def test_disjoint_frames_do_not_prove_registration(self):
        obs = r.Observer("fusion")
        for i in (0,1):
            depth = self.depth.copy()
            depth[:,i::2] = 0.
            self.assertIsNone(obs.observe(depth))
        self.assertTrue(obs.history[-1]["reset"])

    def test_single_and_retry(self):
        for mode,limit in (("single",1),("retry",3)):
            obs = r.Observer(mode)
            for i in range(limit):
                self.assertIsNone(obs.observe(r.masked(self.depth,"strips",i,None)))
            self.assertTrue(obs.finished)

    def test_no_side_channel(self):
        self.assertEqual(r.Observer("fusion").observe(self.depth),
                         r.Observer("single").observe(self.depth))
        with self.assertRaises(ValueError):
            r.Observer("fusion").observe(self.depth[10:])
        with self.assertRaises(ValueError):
            r.Observer("truth")
