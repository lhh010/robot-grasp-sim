import json
import lzma
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from robot_grasp.so101 import causal_unload_deadline as exp


class CausalUnloadDeadlineTests(unittest.TestCase):
    def test_all_native_phases(self):
        cfg=exp.configs()
        self.assertEqual(len(cfg),93)
        self.assertEqual(len(set(cfg)),93)
        for period in (1,10,20):
            for stress in exp.STRESSES:
                self.assertEqual([phase for p,phase,s in cfg if p==period and s==stress],list(range(period)))

    def test_arrived_only_no_future(self):
        _,trace=exp.read_training()[0]
        signal=exp.sensor(trace)
        onset=400
        cfg=(10,4,"delayed")
        ts,arr,x=exp.acquisition(signal,onset,cfg,[2])
        before=exp.feature((ts,arr,x),onset)
        a=x.copy()
        a[arr>onset+exp.DEADLINE]=np.nan
        after=exp.feature((ts,arr,a),onset)
        np.testing.assert_array_equal(before[0],after[0])
        self.assertEqual(before[1],after[1])
        a[arr<=onset+exp.DEADLINE]=np.nan
        self.assertEqual(exp.feature((ts,arr,a),onset),(None,None))

    def test_drop_can_leave_unknown(self):
        signal=np.ones((500,3))
        unknown=0
        for phase in range(20):
            p=exp.acquisition(signal,400,(20,phase,"loss"),[2])
            f,age=exp.feature(p,400)
            unknown+=f is None
        self.assertGreater(unknown,0)

    def test_packet_delay_and_last_age(self):
        ts=np.array([90,100,110,140,410,420,430,440,450])
        arr=ts+10
        x=np.ones((len(ts),3))
        a,age=exp.feature((ts,arr,x),400)
        self.assertEqual(age,10)
        self.assertEqual(a.tolist(),[1.]*6)
        with self.assertRaises(ValueError):
            exp.feature((ts,ts-1,x),400)

    def test_no_hidden_fields(self):
        _,trace=exp.read_training()[0]
        altered=trace.copy()
        altered[:,3:]+=999
        np.testing.assert_array_equal(exp.sensor(trace),exp.sensor(altered))
        with self.assertRaises(ValueError):
            exp.acquisition(altered,400,(1,0,"clean"),[2])

    def test_smoke_and_training_reproduce(self):
        r=json.loads((exp.ROOT/"smoke.json").read_bytes())
        self.assertTrue(r["zero_shift_equal"])
        self.assertTrue(r["passed"])
        x,y=exp.training_inputs(exp.read_training())
        model=exp.train_model(x,y)
        stored=exp.frozen(exp.ROOT)
        self.assertEqual(len(x),stored["training_count"])
        for k in ("mean","scale","coeff"):
            np.testing.assert_allclose(model[k],stored[k],rtol=1e-12,atol=1e-12)
        self.assertEqual(model["hand"]["direction"],stored["hand"]["direction"])
        self.assertAlmostEqual(model["hand"]["threshold"],stored["hand"]["threshold"],places=12)

    def test_disjoint_cohorts_and_paired_shift(self):
        d,h=exp.jobs("dev"),exp.jobs("holdout")
        self.assertEqual(len(d),84)
        self.assertEqual(len(h),840)
        self.assertTrue(set(j[0] for j in d).isdisjoint(j[0] for j in h))
        self.assertTrue(set(j[1:5] for j in d).isdisjoint(j[1:5] for j in h))
        for a,b in zip(d[::2],d[1::2],strict=True):
            self.assertEqual(a[:-1],b[:-1])
            self.assertEqual((a[-1],b[-1]),(0,20))

    def test_archived_replay_and_no_holdout(self):
        a=exp.run(exp.ROOT,"dev",False)
        self.assertEqual(a["total"]["learned"]["all_phase_cross"],24)
        self.assertFalse(a["passed"])
        self.assertFalse((exp.ROOT/"holdout").exists())
        with self.assertRaisesRegex(ValueError,"development gate failed"):
            exp.hold_guard(exp.ROOT)
        for c in a["cases"]:
            if c["truth"]["cross"] is not None:
                self.assertGreater(c["truth"]["cross"],c["deadline"]+exp.LEAD)

    def test_archive_roundtrip(self):
        j,z=exp.read_training()[0]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.xz"
            exp.archive(p,[(j,z)])
            (job,a),=exp.read_archive(p)
            self.assertEqual(job,j)
            np.testing.assert_array_equal(a,z)

    def test_manifest_guard(self):
        with patch.object(exp,"hashes",return_value={"changed":"yes"}):
            with self.assertRaisesRegex(ValueError,"frozen inputs changed"):
                exp.frozen(exp.ROOT)


if __name__=="__main__":
    unittest.main()
