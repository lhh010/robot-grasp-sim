import json
import unittest

import numpy as np

from robot_grasp.so101 import unload_timing as audit


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.job, cls.trace = audit.risk.base.load(audit.risk.ROOT/"dev/001.xz")
        cls.windows = dict(audit.windows(cls.job, cls.trace))

    def test_original_inputs(self):
        for name, stream in (("normal_0","normal"), ("empty_0","empty"),
                             ("phase_0","empty_noise_slow"), ("onset_600","empty")):
            np.testing.assert_array_equal(self.windows[name],
                                          audit.risk.observe(self.job,self.trace,stream))

    def test_phase_is_causal(self):
        noisy = audit.risk.observe(self.job,self.trace,"empty_noise")
        for p in range(10):
            sampled = self.windows[f"phase_{p}"]
            t = np.arange(p,len(noisy))
            np.testing.assert_array_equal(sampled[p:],noisy[t-(t-p)%10])

    def test_onset_only_changes_low_table_reading(self):
        raw = self.windows["normal_0"]
        for onset in audit.ONSETS:
            expected = raw.copy()
            mask = (np.arange(90,750)>=onset) & (raw[:,0]<.015*9.81)
            expected[mask,0] = 0
            np.testing.assert_array_equal(self.windows[f"onset_{onset}"],expected)

    def test_dev_archive(self):
        self.assertEqual(audit.audit("dev"),json.loads((audit.ROOT/"dev.json").read_bytes()))
