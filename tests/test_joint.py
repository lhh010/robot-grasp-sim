"""Joint action set, PPO gradient and persistent-table execution tests."""
import unittest

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import HEIGHT, WIDTH, layout
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.clutter.joint_policy import FEATURES, actions, load, probabilities, select
from robot_grasp.clutter.push_grasp import plan_push
from robot_grasp.clutter.train_joint import update


class JointTest(unittest.TestCase):
    def test_choose_before_blockage(self):
        ps = list(layout(np.random.default_rng(82000)).values())
        opts,x = actions(ps,{},[])
        self.assertIsNone(plan_push(ps,{},[]))
        self.assertGreater(len({a["mm"] for a in opts if "mm" in a}),1)
        self.assertGreater(len({a["target"] for a in opts if "mm" in a}),1)
        self.assertEqual(x.shape,(len(opts),len(FEATURES)))
        w = np.zeros(len(FEATURES))
        w[0] = 10
        self.assertIn("mm",select(ps,{},[],w)[0])
        self.assertNotIn("mm",select(ps,{},[],-w)[0])
        self.assertAlmostEqual(probabilities(x,load()).sum(),1)

    def test_limits(self):
        ps = list(layout(np.random.default_rng(82000)).values())
        history = [{"target":"cube","reason":"force"}]*2
        self.assertFalse(any("mm" in a for a in actions(ps,{},history)[0]))
        self.assertEqual(select(ps,{p.shape:2 for p in ps},[],load()),(None,None))

    def test_update_favors_rewarded_action(self):
        x = np.eye(2,len(FEATURES))
        w = np.zeros(len(FEATURES))
        update([([(x,0,.5,1.)],1), ([(x,1,.5,-1.)],0)], w,{},.1)
        self.assertGreater(probabilities(x,w)[0],.5)

    def test_execute_joint_policy(self):
        env = Table()
        env.setup(96071,"joint")
        with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
            list(env.run_table(renderer))
        self.assertEqual(len(env.scans),len(env.log)+1)
        self.assertEqual(len(env.decisions),len(env.log))
        self.assertTrue(any(s.get("push") for s in env.scans))
        for (x,i,p),s in zip(env.decisions,env.log,strict=True):
            self.assertEqual(i,int((x@load()).argmax()))
            self.assertTrue(0<p<=1)
            self.assertEqual(bool(x[i,0]),s.get("kind")=="push")


if __name__=="__main__":
    unittest.main()
