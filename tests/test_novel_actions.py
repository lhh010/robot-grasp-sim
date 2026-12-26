import copy
import gzip
import json
from pathlib import Path
import unittest

import numpy as np

from robot_grasp.so101 import novel_actions as n
from robot_grasp.robots import novel_height_pick as pick
from robot_grasp.vision import novel_depth_proposals as vision


def obs(top=.02):
    p={"tcp_z_guess_m":top/2,"raw_span_m":.03,"xy_m":list(vision.CAM[:2]),"yaw_deg":5.}
    return dict(candidate=p,observation={"top_m":top,"anisotropy":2.},
                identity="fixture",seed=1,dimensions_mm=[50,30,20],qpos=[1.])


class NovelActionTests(unittest.TestCase):
    def test_split_is_disjoint(self):
        self.assertTrue(set(n.SEEDS["train"]).isdisjoint(n.SEEDS["dev"]))
        self.assertTrue(set(n.DIMS["train"]).isdisjoint(n.DIMS["dev"]))
        self.assertEqual(len(n.items("train"))*len(n.SEEDS["train"])*len(n.ACTIONS),96)
        self.assertEqual(len(n.items("dev"))*len(n.SEEDS["dev"])*len(n.ACTIONS),48)

    def test_effective_height_and_identical_features(self):
        self.assertEqual(n.action_height(obs(.025)["candidate"],.012),.0125)
        self.assertEqual(n.action_height(obs(.025)["candidate"],.013),.013)
        np.testing.assert_array_equal(n.features(obs(.027),0),n.features(obs(.027),1))
        np.testing.assert_array_equal(n.features(obs(.027),2),n.features(obs(.027),3))
        self.assertFalse(np.array_equal(n.features(obs(),0),n.features(obs(),1)))

    def test_observation_only(self):
        source=obs()
        altered=copy.deepcopy(source)
        altered.update(identity="altered",seed=999,dimensions_mm=[100,1,50],qpos=[99.],
                       tactile_after_close=[1e6],truth={"collision":True})
        for a in range(4):
            np.testing.assert_array_equal(n.features(source,a),n.features(altered,a))

    def test_fit_and_action_ceiling(self):
        c=dict(input=obs(.027),actions=[dict(result=dict(success=a>=2,collision=a<2)) for a in range(4)])
        x,y,w=n.training_rows([c])
        self.assertEqual(len(x),2)
        self.assertAlmostEqual(sum(w),1.)
        model=n.fit([c])
        self.assertEqual(model["effective_rows"],2)
        self.assertEqual(n.selected(c["input"],model),2)
        self.assertEqual(n.best_fixed([c]),2)

    def test_baseline_same_runtime_exact(self):
        path=Path("experiments/novel_height_pick/dev/rows.json.gz")
        data=json.loads(gzip.decompress(path.read_bytes()))
        o=next(x for x in data["inputs"] if x["identity"]=="dev_0" and x["seed"]==pick.DEV[0])
        item=vision.Fixture(o["identity"],"box",tuple(o["dimensions_mm"]))
        plain=pick.trial(pick.Trial("so101",item),o,"floor")
        e=n.ActionTrial(item)
        r=n.trial(e,o,0)
        for k,v in plain.items():
            if k!="policy":
                self.assertEqual(r[k],v,k)
        # Force override remains instance-scoped, original action ramp not changed.
        e.phase="close";e.grip=.46
        self.assertAlmostEqual(e.closing_effort(.435,89),-.23)
        self.assertEqual(pick.GRIP,.435)
