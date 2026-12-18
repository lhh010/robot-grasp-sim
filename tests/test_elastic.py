"""Regression tests for the matched elastic experiments and PPO math."""
import unittest

import numpy as np

from robot_grasp.core.elastic import Elastic, Probe, MAX_MM
from robot_grasp.core.train_ppo import advantages, load_actor, Net, update


class SpringTest(unittest.TestCase):
    def test_contact_compresses_then_rebounds(self):
        env = Elastic()
        env.prepare(np.random.default_rng(42))
        list(env.run())
        self.assertTrue(env.score["success"], env.score)
        self.assertGreater(env.max_mm, 3)
        self.assertLess(env.max_mm, MAX_MM)
        self.assertLess(env.compression, .1)
        self.assertAlmostEqual(sum(env.m.body_mass[env.cube:]), env.mass)

    def test_matched_checkpoint_is_full_replay(self):
        env = Elastic(True)
        p = Probe(env, 300, True)
        tree = p.finish(env, "tree")
        fixed = p.finish(env, "fixed")
        self.assertEqual(fixed["slip_mm"], tree["slip_mm"])
        self.assertEqual(fixed["actions"][0], .55)
        self.assertEqual(tree["actions"][0], .73)
        env.strategy = "tree"
        env.prepare(np.random.default_rng(300))
        list(env.run())
        self.assertEqual(env.score, tree)
        self.assertTrue(fixed["lost"])

    def test_compact_policy(self):
        env = Elastic()
        env.actor = load_actor()
        p = Probe(env, 42, False)
        result = p.finish(env, "ppo")
        self.assertTrue(result["actions"])
        self.assertTrue(all(.39 <= a <= .79 for a in result["actions"]))
        self.assertEqual(result, p.finish(env, "ppo"))


class PPOTest(unittest.TestCase):
    def test_gae_terminal(self):
        steps = [(None, 0, 0, .5, 1.), (None, 0, 0, .25, 2.)]
        last, first = advantages(steps, gamma=.9, lam=1.)
        self.assertAlmostEqual(last[-1], 2)
        self.assertAlmostEqual(first[-1], 2.8)
        self.assertAlmostEqual(first[-2], 2.3)

    def test_rewarded_direction(self):
        rng = np.random.default_rng(2)
        actor, critic = Net(rng), Net(rng)
        x = np.zeros(5)
        mean = actor.forward(x)[0]
        data = [(x, mean+.2, mean, 1., 1.), (x, mean-.2, mean, -1., -1.)]
        update(actor, critic, data, .4)
        self.assertGreater(actor.forward(x)[0], mean)


if __name__ == "__main__":
    unittest.main()
