import json
import lzma
import unittest

import numpy as np

from robot_grasp.so101 import shear_probe as a


class ShearTests(unittest.TestCase):
    def test_replay(self):
        rows = [json.loads(lzma.decompress(p.read_bytes()))
                for p in sorted((a.ROOT/"dev").glob("*.xz"))]
        self.assertEqual(a.analyze(rows,"dev"),json.loads((a.ROOT/"dev/summary.json").read_bytes()))
        with self.assertRaisesRegex(ValueError,"gate failed"):
            a.guard(a.ROOT)
        with self.assertRaises(ValueError):
            a.analyze(rows[::-1],"dev")

    def test_force_limited_motion(self):
        for job in a.jobs("dev")[:3]:
            row = a.simulate(job)
            raw = np.array(row["trace"])
            self.assertLessEqual(abs(raw[:,6]).max(),.65)
            self.assertGreater(raw[:,3].max(),.03)
            self.assertLess(a.evaluate(row)["load_error_g"],5)
            self.assertEqual(raw.shape,(a.STEPS,16 if job[-1]=="direct" else 23))

    def test_controlled_signals(self):
        z = np.zeros((a.STEPS,6))
        z[:,3:] = .01
        z[-a.WINDOW:,1:3] = [.003,.0025]
        self.assertTrue(a.decide(z)["both"])
        z[-a.WINDOW:,2] -= .00005
        self.assertFalse(a.decide(z)["both"])
        z[-a.WINDOW:,4] = 0
        self.assertFalse(a.decide(z)["upper"])
        z[0,0] = np.nan
        with self.assertRaises(ValueError):
            a.decide(z)

    def test_matched_mass(self):
        self.assertEqual(len({a.bench(x)[1] for x in a.jobs("dev")[:3]}),1)
        self.assertTrue(set(a.ITEMS["dev"]).isdisjoint(a.ITEMS["holdout"]))
        self.assertTrue(set(a.SEEDS["dev"]).isdisjoint(a.SEEDS["holdout"]))
