import unittest
import numpy as np
from robot_grasp.mug.mug_ppo import features, probabilities, reward
from robot_grasp.mug.mug_thread import POSES, Threading, attempt
from robot_grasp.household.household_learning import reset_scene
from robot_grasp.household.mug_grasp_samples import MUG


class ThreadingTests(unittest.TestCase):
    def test_extension_is_optional_and_physical(self):
        stock = Threading(1.,False)
        pin = Threading(1.)
        self.assertIsNone(stock.pin)
        self.assertEqual(pin.m.ngeom,stock.m.ngeom+2)
        self.assertEqual(pin.m.neq,stock.m.neq)
        self.assertEqual(pin.m.geom_bodyid[pin.pin],pin.ids[0])
        self.assertTrue(pin.m.geom_contype[pin.pin])
        self.assertAlmostEqual(pin.m.body_mass[pin.ids[0]]-stock.m.body_mass[stock.ids[0]],.001)

    def test_mask(self):
        w = dict(hidden=np.ones((9,2)),actor=np.ones((2,3)))
        x = features([.49,-.15,0,1])
        np.testing.assert_allclose(probabilities(x,w,np.array([True,False,True])),[.5,0,.5])
        with self.assertRaises(ValueError):
            probabilities(x,w,np.zeros(3,bool))

    def test_return_needs_safe_release(self):
        fail = dict(success=False,damage=True,hit=False,reason="damage",
                    loaded=True,raised=True,duration=10.)
        self.assertLess(reward(fail),0.)
        self.assertGreater(reward(dict(fail,success=True,reason="pass",damage=False)),0.)

    def test_swept_collision_rejects_before_execution(self):
        e = Threading(.91)
        xy,a = reset_scene(e,MUG,1980000,.91)
        t,q = e.d.time,e.d.qpos.copy()
        r = attempt(e,1980000,(xy,a,.91),POSES[10])
        self.assertEqual(r["reason"],"blocked")
        self.assertEqual(e.d.time,t)
        np.testing.assert_allclose(e.d.qpos,q)

    def test_saved_policy_and_pairs(self):
        import json
        from robot_grasp.mug.mug_ppo import ROOT, fit
        from robot_grasp.mug.mug_rollouts import TRAIN
        from robot_grasp.mug.mug_thread_bench import TEST, order
        rows = [json.loads(line) for line in (ROOT/"train.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows),360)
        self.assertTrue({s for s,_ in TRAIN}.isdisjoint(s for s,_ in TEST))
        results = [json.loads(line) for line in (ROOT/"test.jsonl").read_text().splitlines()]
        for tool,name in [(True,"pin"),(False,"stock")]:
            model = fit(rows,tool)
            with np.load(ROOT/(name+".npz")) as weights:
                for key in ("trace","actor","hidden","critic"):
                    np.testing.assert_allclose(model[key],weights[key],atol=1e-7)
            for fixed,label in [(False,"_ppo"),(True,"_fixed")]:
                group = [r for r in results if r["policy"]==name+label]
                self.assertEqual([(r["seed"],r["scale"]) for r in group],TEST)
                for r in group:
                    x,y,a,s = r["obs"]
                    seq = order((np.array([x,y]),a,s),tool,fixed)
                    tried = [i for i,_ in r["rejected"]]
                    self.assertEqual(tried,seq[:len(tried)])
                    self.assertEqual(r["action"],seq[len(tried)] if len(tried)<len(seq) else None)
                    if r["loaded"]:
                        self.assertTrue(tool and r["raised"] and r["through"])
