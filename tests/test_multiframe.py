import copy
import json
import unittest

import numpy as np

from robot_grasp.so101 import multiframe as m


class MultiframeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = m.p.cal.load(m.ROOT/"train")
        cls.models = json.loads((m.ROOT/"train/model.json").read_bytes())

    def test_frozen_splits(self):
        for table in (m.SEEDS,m.DIMS):
            values = [v for g in table.values() for v in g]
            self.assertEqual(len(set(values)),len(values))
        m.validate(self.rows,"train")

    def test_corrupt_prefix(self):
        rows = self.rows.copy()
        rows[0] = copy.deepcopy(rows[0])
        next(m.groups(rows))[2][-1]["prefixes"]["90"] = "mismatch"
        with self.assertRaises(ValueError):
            m.validate(rows,"train")

    def test_only_delivered_samples(self):
        obs,_,g = next(m.groups(self.rows))
        samples = g[0]["samples"]
        changed = copy.deepcopy(samples)
        for i,s in enumerate(changed):
            s["desk_N"] = s["rise_m"] = 999
            if i>=7:
                s["normal_N"] = [777.,777.]
                s["shear_N"] = 999.
        for a,b in zip(m.draws(obs,samples),m.draws(obs,changed)):
            self.assertEqual(a[:4],b[:4])
            np.testing.assert_array_equal(a[4],b[4])

    def test_masked_normal_and_empty_packet(self):
        np.testing.assert_array_equal(m.inputs([None]*7,[[999.,1.]]*7),np.zeros(31))
        x = m.inputs([.5]+[None]*6,[[.2,.5]]+[[99.,1.]]*6)
        self.assertAlmostEqual(x[15],.2)
        self.assertAlmostEqual(x[23],.3)

    def test_replays_v098(self):
        obs,_,g = next(m.groups(self.rows))
        source = [s["shear_N"] for s in g[0]["samples"]]
        r = next(m.cases(self.rows))
        models = {k:dict(v,gate=None) for k,v in self.models.items()}
        picks = m.policies(r,models)
        rng = m.d.channel_rng(obs)
        for i in range(m.d.DRAWS):
            idx,_ = m.d.decision_record("sequential",90,source,m.d.realization(rng))
            self.assertEqual(picks["sequential"][i],{0:0,1:1,3:2}[idx])
            self.assertEqual(picks["combined"][i],1)

    def test_timing_and_fallback(self):
        r = dict(early=np.array([True,False,False,False]),eligible=np.array([False,False,True,True]))
        np.testing.assert_array_equal(m.choose(r,np.array([0.,0.,.02,.1]),.1),[1,2,0,2])

    def test_rejection_is_counted(self):
        row = dict(input=self.rows[0]["input"],arms={"so101":dict(values={})})
        r = next(m.cases([row]))
        models = {k:dict(v,gate=.2) for k,v in self.models.items()}
        result = m.score(r,models)
        for v in result["results"].values():
            self.assertEqual(v["means"]["reject"],1)
            self.assertEqual(v["means"]["strict"],0)
