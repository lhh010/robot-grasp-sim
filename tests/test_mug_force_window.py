import unittest

import numpy as np

from robot_grasp.so101 import mug_force_window as m


class MugForceWindowTests(unittest.TestCase):
    def test_nominal_floor_preserves_other_coordinates_and_never_lowers(self):
        low=np.array([.2,-.2,-.6,.8])
        high=np.array([.2,-.2,.6,.8])
        x=m.command(low,.46)
        np.testing.assert_array_equal(x[[0,1,3]],low[[0,1,3]])
        self.assertEqual(x[2],0.)
        self.assertEqual(low[2],-.6)
        np.testing.assert_array_equal(m.command(high,.46),high)

    def test_select_only_clean_dev_gain_and_choose_lower_tie(self):
        train=[]
        for seed in m.DEV:
            for mode in ("actor","rule",*(f"floor_{f:.2f}" for f in m.FLOORS)):
                gain=seed==m.DEV[0] and mode in ("floor_0.42","floor_0.44","floor_0.46")
                harm=seed==m.DEV[1] and mode=="floor_0.42"
                train.append(dict(seed=seed,mode=mode,split="dev",item="mug",strict=gain,
                                  events={"collision":{}} if harm else {}))
        self.assertEqual(m.select(train)["selected"],.44)
        with self.assertRaises(ValueError):
            m.select([dict(x,split="test") for x in train])

    def test_upright_and_retention_observer_does_not_change_score(self):
        trace=m.WindowContinuous("so101","mug")
        baseline=m.r.TraceContinuous("so101","mug")
        for t in (trace,baseline):
            t.reset(5600100,True)
            t.evaluate(np.zeros(4))
        self.assertEqual(trace.score,baseline.score)
        self.assertEqual(len(trace.settle),m.gate.WINDOW)
        self.assertGreater(trace.events["desk_after_air"]["t"],trace.events["airborne"]["t"])
        self.assertIn("acquired",trace.events)

    def test_gate_rejects_side_lying_legacy_pose(self):
        case=m.gate.control_pose(True)
        self.assertTrue(case["legacy_pose_checks"])
        self.assertFalse(case["settled"]["upright_bottom_supported"])


if __name__=="__main__":
    unittest.main()
