import copy
import unittest
from unittest.mock import Mock

import numpy as np

from robot_grasp.robots import early_grasp_risk as e


class EarlyRiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = e.p.cal.load(e.TRAIN)

    def test_independent_holdout(self):
        for split in e.p.SEEDS:
            self.assertTrue(set(e.SEEDS).isdisjoint(e.p.SEEDS[split]))
            self.assertTrue(set(e.DIMS).isdisjoint(e.p.DIMS[split]))

    def test_model_training(self):
        ref = e.frozen()
        for m,v in e.train().items():
            self.assertEqual(v["features"],ref[m]["features"])
            self.assertEqual(v["n"],256)
            for k in ("weights","center","scale"):
                np.testing.assert_allclose(v[k],ref[m][k],atol=1e-11,rtol=0.)
        wrong = Mock()
        wrong.read_bytes.return_value = b"{}"
        with self.assertRaises(ValueError):
            e.frozen(wrong)

    def test_inputs_exclude_truth_and_outcome(self):
        obs,arm,_,r = next(e.examples(self.rows))
        altered = copy.deepcopy(obs)
        altered.update(seed=-1,identity="other",dimensions_mm=None,qpos=None,qvel=None)
        windows = {k:[{"normal":x["normal"]} for x in v] for k,v in r["windows"].items()}
        for m in e.MODELS:
            a = e.inputs(obs,arm,r["grip"],r["windows"],m)
            b = e.inputs(altered,arm,r["grip"],windows,m)
            self.assertEqual(len(a),len(e.feature_names(m)))
            np.testing.assert_array_equal(a,b)

    def test_no_future_samples(self):
        o,a,_,r = next(e.examples(self.rows))
        self.assertEqual(len(e.inputs(o,a,.46,{},"vision")),8)
        self.assertEqual(len(e.inputs(o,a,.46,{"close":r["windows"]["close"]},"close")),20)
        window = [{"normal":[i,0.]} for i in range(50)]
        self.assertEqual(e.sensor_window(window)[:,0].tolist(),[9,19,29,39,49])
        with self.assertRaises(ValueError):
            e.sensor_window(window+[{"normal":[0.,0.]}])

    def test_metrics_do_not_treat_rejects_as_predictions(self):
        self.assertEqual(e.metrics([]),{"n":0})
        def record(failure,risk):
            return dict(failed=failure,predictions=dict.fromkeys((*e.MODELS,"rule"),risk))
        result = e.metrics([record(False,.5),record(True,.3)])
        self.assertEqual(result["lift"]["false_alarm"],1)
        self.assertEqual(result["lift"]["miss"],1)
        self.assertAlmostEqual(result["vision"]["brier"],.37)
