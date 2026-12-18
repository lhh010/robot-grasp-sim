"""Causality, matched disturbances and model regression tests."""
import unittest

import numpy as np

from robot_grasp.tactile.sensor_lab import check, configure
from robot_grasp.tactile.sensors import SensorCarry, TactileBus, network, MODEL, ROBUST
from robot_grasp.tactile.tactile import Carry, Start, load_feedback
from robot_grasp.core.train_ppo import WEIGHTS


class BusTests(unittest.TestCase):
    def test_latency_and_reset(self):
        a = TactileBus(6, 0, 2, False)
        values = np.arange(5.)+1
        self.assertIsNone(a.receive(values))
        self.assertIsNone(a.receive(values+1))
        np.testing.assert_equal(a.receive(values+10), values)
        np.testing.assert_equal(a.receive(values+100), values+1)

    def test_seed_matches_before_filter(self):
        raw = TactileBus(17, 1, 0, False)
        filtered = TactileBus(17, 1, 0, True)
        x = np.ones(5)
        first = raw.receive(x)
        self.assertFalse(np.array_equal(first, x))
        np.testing.assert_equal(first, filtered.receive(x))
        np.testing.assert_allclose(filtered.receive(x), .45*raw.receive(x)+.55*first)
        np.testing.assert_equal(first, TactileBus(17, 1, 0, False).receive(x))

    def test_training_seeds_rejected(self):
        for path in (WEIGHTS, MODEL, ROBUST):
            with np.load(path, allow_pickle=False) as weights:
                seed = int(weights["seed"])
            with self.assertRaises(ValueError):
                check(seed-2, 3)

    def test_causal_and_nonnegative(self):
        a = TactileBus(12, 1., 3, True)
        b = TactileBus(12, 1., 3, True)
        for i in range(3):
            self.assertIsNone(a.receive(np.zeros(5)))
            self.assertIsNone(b.receive(np.zeros(5)))
        for i in range(3):
            packet = a.receive(np.ones(5))
            np.testing.assert_equal(packet, b.receive(np.full(5, 100.)))
            self.assertTrue((packet[:4] >= 0).all())
        self.assertFalse(np.array_equal(a.receive(np.ones(5)), b.receive(np.ones(5))))


class PairedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = SensorCarry()
        cls.start = Start(cls.env, 31001, False)

    def test_clean_is_original_policy(self):
        env = self.env
        configure(env, self.start.seed, "clean", "feedback")
        ref = self.start.finish(Carry(), load_feedback())
        result = self.start.finish(env, load_feedback())
        self.assertEqual(ref, result)
        self.assertEqual(len(env.packets), len(result["trace"]))

    def test_no_future_leak(self):
        env = self.env
        configure(env, self.start.seed, "mixed", "feedback")
        seen = []
        def spy(x):
            seen.append(x.copy())
            return 0.
        self.start.finish(env, spy)
        np.testing.assert_equal(np.array(seen[:2])[:, :4], np.zeros((2, 4)))
        self.assertEqual(env.packets[:2], [None, None])
        self.assertIsNotNone(env.packets[2])

    def test_robust_replay(self):
        env = self.env
        configure(env, self.start.seed, "stress", "robust")
        net = network()
        result = self.start.finish(env, lambda x: net.forward(x)[0])
        packets = env.packets
        env.prepare(np.random.default_rng(self.start.seed))
        list(env.run())
        self.assertEqual(env.score, result)
        self.assertEqual(env.packets, packets)


if __name__ == "__main__":
    unittest.main()
