import json
import lzma
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from robot_grasp.so101 import load_transient_risk as exp


class LoadTransientRiskTests(unittest.TestCase):
    def test_strict_sensor_whitelist_and_missing(self):
        model=exp.frozen_model(exp.ROOT)
        for bad in (None,np.zeros((exp.PREFIX,4)),np.zeros((exp.bench.END,3)),
                    np.full((exp.PREFIX,3),np.nan)):
            self.assertFalse(exp.decide(bad,model)["veto"])
            self.assertIsNone(exp.decide(bad,model)["risk"])

    def test_prefix_ignores_future_and_hidden(self):
        _, trace=exp.read_training()[0]
        altered=trace.copy()
        altered[:,3:]+=999
        altered[exp.PREFIX:,:3]+=999
        np.testing.assert_array_equal(exp.prefix(trace),exp.prefix(altered))

    def test_causal_hold(self):
        signal=np.ones((exp.PREFIX,3))
        signal[:,0]=np.arange(exp.PREFIX)*.01+1
        nominal=exp.observed(signal,"nominal",[9])
        for stream,step in (("100hz",10),("50hz",20)):
            sampled=exp.observed(signal,stream,[9])
            np.testing.assert_array_equal(sampled,nominal[(np.arange(exp.PREFIX)//step)*step])

    def test_false_empty_only_phase_and_table(self):
        signal=np.full((exp.PREFIX,3),.01)
        nominal=exp.observed(signal,"nominal",[9])
        fault=exp.observed(signal,"false_empty",[9])
        np.testing.assert_array_equal(fault[:exp.bench.UP],nominal[:exp.bench.UP])
        np.testing.assert_array_equal(fault[:,1:],nominal[:,1:])
        self.assertTrue(np.all(fault[exp.bench.UP:,0]==0))

    def test_training_reproduces_weights(self):
        x,y=exp.training_inputs(exp.read_training())
        self.assertEqual(x.shape,(56*6,42))
        self.assertEqual(sum(y==0),8*6)
        actual=exp.fit(x,y)
        stored=exp.frozen_model(exp.ROOT)
        for k in actual:
            np.testing.assert_allclose(actual[k],stored[k],rtol=1e-12,atol=1e-12)

    def test_cohorts_disjoint(self):
        d,h=exp.jobs("dev"),exp.jobs("holdout")
        train=exp.attached.jobs("dev")
        self.assertEqual(len(d),84)
        self.assertEqual(len(h),420)
        for a,b in ((d,h),(d,train),(h,train)):
            self.assertTrue(set(x[0] for x in a).isdisjoint(x[0] for x in b))
            self.assertTrue(set(x[1:5] for x in a).isdisjoint(x[1:5] for x in b))

    def test_archive_exact_roundtrip(self):
        rows=exp.read_training()[:2]
        with tempfile.TemporaryDirectory() as t:
            f=Path(t)/"a.xz"
            exp.archive(f,rows)
            for (j,a),(k,b) in zip(rows,exp.read_archive(f),strict=True):
                self.assertEqual(j,k)
                np.testing.assert_array_equal(a,b)

    def test_independent_archive_replay_and_refused_holdout(self):
        result=exp.run(exp.ROOT,"dev",False)
        self.assertNotEqual(result["co_lift"],0)
        self.assertFalse(result["passed"])
        with self.assertRaisesRegex(ValueError,"development gate failed"):
            exp.guard(exp.ROOT)
        self.assertFalse((exp.ROOT/"holdout").exists())

    def test_manifest_refuses_modified_inputs(self):
        with patch.object(exp,"hashes",return_value={"changed":"yes"}):
            with self.assertRaisesRegex(ValueError,"training inputs changed"):
                exp.frozen_model(exp.ROOT)


if __name__=="__main__":
    unittest.main()
