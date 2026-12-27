import copy
import json
import unittest

import numpy as np

from robot_grasp.so101 import fresh_contact as f
from robot_grasp.so101 import contour_tactile as prev


class FreshContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = f.p.cal.load(f.ROOT/"dev/box")

    def test_cohort(self):
        for source in (prev,f.a,f.live,f.s,f.a.q):
            for table,key in ((f.DIMS,"DIMS"),(f.SEEDS,"SEEDS")):
                self.assertTrue(set(table["holdout"]).isdisjoint(getattr(source,key)["holdout"]))
        self.assertEqual(len(f.SEEDS["holdout"]),12)
        self.assertEqual(len(f.DIMS["holdout"]),5)

    def test_only_background_can_be_stale(self):
        image = np.full((320,320),.26,dtype="<f4")
        image[130:190,130:190] = .225
        plan = dict(image=image,candidate=f.e.proposal(image),frame=1)
        for y in (128,130,160,191):
            current = image.copy()
            current[y,160] = 0
            self.assertIsNone(f.fresh(plan,current)[0])
        current = image.copy()
        current[127,160] = 0
        projected,reason = f.fresh(plan,current)
        self.assertEqual(reason,"supported")
        self.assertEqual(projected["candidate"],plan["candidate"])

    def test_no_ghost_pose_after_four_flips(self):
        old = np.full((320,320),.26,dtype="<f4")
        old[120:200,120:200] = .22
        new = np.roll(old,4,axis=1)
        results = f.stress(old,new,new)
        for case in f.HIDDEN:
            x = results[case+"_moved"]
            self.assertTrue(x["old"]["false_accept"])
            self.assertFalse(x["fresh"]["accepted"])
            self.assertFalse(x["persistent"]["accepted"])
            self.assertTrue(x["restored"]["accepted"])
            self.assertFalse(x["restored"]["false_accept"])
            self.assertFalse(results[case+"_stationary"]["fresh"]["accepted"])

    def test_retry_requires_valid_roi(self):
        x = np.full((320,320),.26,dtype="<f4")
        x[130:190,130:190] = .225
        x[65,65] = np.nan
        self.assertIsNone(f.retry(x)["candidate"])

    def test_decision_state_is_verified(self):
        row = copy.deepcopy(next(row for row in self.rows if row["case"]=="sparse"))
        f.verify_vision(row,"dev")
        row["result"]["input"]["qpos"][0] += .001
        with self.assertRaises(ValueError):
            f.verify_vision(row,"dev")

    def test_dev_rejections_keep_denominator(self):
        data = json.loads((f.ROOT/"dev/summary.json").read_bytes())
        for shape in f.s.SHAPES:
            report = data["shapes"][shape]
            self.assertEqual(report["all"]["n"],30)
            self.assertEqual(report["by_case"]["permanent"]["policies"]["combined"]["reject"],6)
            self.assertEqual(report["motion_physics"]["strict"],10)
