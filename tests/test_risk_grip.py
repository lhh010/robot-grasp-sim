"""Risk-gate policy and empirical calibration behavior."""
import unittest
from unittest.mock import patch
import numpy as np
from robot_grasp.so101 import risk_grip as r


class RiskGripTests(unittest.TestCase):
    def test_disjoint_cohorts(self):
        dims=[d for split in r.DIMS.values() for d in split]
        seeds=[s for split in r.SEEDS.values() for s in split]
        self.assertEqual(len(dims),len(set(dims)))
        self.assertEqual(len(seeds),len(set(seeds)))
        self.assertEqual(len(r.DIMS["holdout"])*len(r.SEEDS["holdout"]),60)

    def test_gate_risk_cost_missing_and_fallback(self):
        prob=np.zeros((3,3,6))
        prob[:,:,:2]=.95
        load=np.array([[3.,4.,5.],[4.,3.,5.],[3.,4.,5.]])
        prob[0,0,2]=.3
        prob[1,1,1]=.7
        np.testing.assert_array_equal(r.learned_select(prob,load,[True,True,False],(.9,.1)),[1,0,2])
        np.testing.assert_array_equal(r.learned_select(prob,load,[True]*3,None),[2,2,2])
        np.testing.assert_array_equal(r.learned_select(prob,load+np.array([3.,3.,0]),[True]*3,(.9,.1)),[2,2,2])

    def test_binary(self):
        for packets,expected in [([None]*3,2),([.735,None,None],0),([.8,None,None],2),([1.1,None,None],2)]:
            self.assertEqual(r.decide("binary",None,None,packets),expected)

    def test_paired_counts(self):
        a=[dict.fromkeys(r.OUTCOMES,False) for _ in range(3)]
        a[2]["strict"]=a[2]["clean"]=True
        a[0]["collision"]=True
        c=r.changes(a,2,np.array([0,2,0,1]))
        self.assertEqual(c["strict_removed"],3)
        self.assertEqual(c["collision_new"],2)
        self.assertEqual(c["clean_removed"],3)

    def test_calibration_rejects_new_harm_and_prefers_cost_savings(self):
        prob=np.zeros((r.DRAWS,3,len(r.OUTCOMES)))
        prob[:,:,:2]=.99
        load=np.tile([1.,2.,3.],(r.DRAWS,1))
        a=[dict.fromkeys(r.OUTCOMES,False)|{"normal_Ns":v} for v in [1.,2.,3.]]
        for lane in a: lane["strict"]=lane["clean"]=True
        a[0]["collision"]=True
        x=np.ones((r.DRAWS,len(r.FEATURES)))
        row=(None,None,[True]*3,a,x,None,prob,load)
        with patch.object(r,"validate"),patch.object(r,"prepared",return_value=[row]):
            model=r.calibrate([], {})
        self.assertIsNone(model["gate"])
        prob[:,0,2]=.31
        with patch.object(r,"validate"),patch.object(r,"prepared",return_value=[row]):
            model=r.calibrate([], {})
        self.assertEqual(model["gate"],(.98,.02))

    def test_predict_shapes(self):
        m=dict(center=[0]*7,scale=[1]*7,weights=np.zeros((8,18)).tolist(),load_weights=np.zeros((8,3)).tolist())
        p,l=r.predict(m,np.ones((4,7)))
        self.assertEqual(p.shape,(4,3,6))
        self.assertEqual(l.shape,(4,3))
        self.assertTrue((p==.5).all())

    def assert_nested(self, actual, expected):
        if isinstance(expected,dict):
            self.assertEqual(set(actual),set(expected))
            for k in expected: self.assert_nested(actual[k],expected[k])
        elif isinstance(expected,list):
            self.assertEqual(len(actual),len(expected))
            for a,b in zip(actual,expected): self.assert_nested(a,b)
        elif isinstance(expected,float):
            self.assertTrue(np.isclose(actual,expected,atol=1e-10,rtol=1e-10))
        else:
            self.assertEqual(actual,expected)

    def test_archive_if_present(self):
        from pathlib import Path
        import json
        root=Path("experiments/so101_risk_grip")
        if not (root/"holdout/summary.json").exists():
            self.skipTest("archive not yet collected")
        train=r.train(r.p.cal.load(root/"train"))
        self.assert_nested(json.loads(json.dumps(train)),json.loads((root/"train/model.json").read_text()))
        model=r.calibrate(r.p.cal.load(root/"calibration"),train)
        self.assert_nested(json.loads(json.dumps(model)),json.loads((root/"calibration/model.json").read_text()))
        summary=r.summarize(r.p.cal.load(root/"holdout"),"holdout",model)
        self.assert_nested(summary,json.loads((root/"holdout/summary.json").read_text()))


if __name__=="__main__":
    unittest.main()
