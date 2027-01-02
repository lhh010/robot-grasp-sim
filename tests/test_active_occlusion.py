import json
import lzma
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from robot_grasp.so101 import active_occlusion as p


class ActiveOcclusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=json.loads(lzma.decompress((p.ROOT/"smoke-raw.xz").read_bytes()))
        cls.smoke=json.loads((p.ROOT/"smoke.json").read_text())

    def test_cohorts(self):
        self.assertEqual(len(p.jobs("dev")),30)
        self.assertEqual(len(p.jobs("holdout")),300)
        self.assertFalse(set(p.SEEDS["dev"])&set(p.SEEDS["holdout"]))
        self.assertFalse(set(p.ITEMS["dev"])&set(p.ITEMS["holdout"]))

    def test_camera_rotation(self):
        for key in p.VIEWS:
            _,rot=p.camera(key)
            np.testing.assert_allclose(rot.T@rot,np.eye(3),atol=1e-7)
            self.assertAlmostEqual(np.linalg.det(rot),1)

    def test_mirrored_smoke(self):
        clear,left,right,blocked,lookalike=self.smoke
        self.assertTrue(clear["arms"]["first"]["correct"])
        self.assertEqual(left["side"],"plus")
        self.assertEqual(right["side"],"minus")
        self.assertTrue(right["arms"]["selected"]["correct"])
        self.assertFalse(right["arms"]["fixed"]["admit"])
        for x in (blocked,lookalike):
            self.assertTrue(all(not z["admit"] for z in x["arms"].values()))

    def test_equal_view_budget(self):
        for x in self.smoke:
            self.assertEqual(x["arms"]["fixed"]["views"],x["arms"]["selected"]["views"])
            self.assertEqual(x["arms"]["first"]["views"],1)

    def test_marker_absence(self):
        obs=p.observations(self.raw[0]["frames"]["front"],"front")
        obs["red"][:]=False
        self.assertIsNone(p.estimate([obs]))

    def test_truth_not_policy_input(self):
        row=self.raw[0]
        candidate=p.evaluate(row)["arms"]["selected"]["candidate"]
        fake=dict(row,truth=dict(row["truth"],center=[0.,0.]))
        result=p.evaluate(fake)["arms"]["selected"]
        self.assertEqual(candidate,result["candidate"])
        self.assertTrue(result["wrong"])

    def test_unsafe_volume(self):
        c=self.smoke[0]["arms"]["first"]["candidate"]
        a,b=p.volumes(c["center"],c["top"],c["half"],c["axis"])[0]
        truth=dict(self.raw[0]["truth"],obstacles=[dict(lo=a.tolist(),hi=b.tolist())])
        self.assertTrue(p.score(c,truth)["unsafe"])

    def test_exact_smoke_and_failed_gate(self):
        for row,z in zip(self.raw,self.smoke,strict=True):
            self.assertEqual(p.evaluate(row),z)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            (path/"dev").mkdir()
            (path/"dev/summary.json").write_text('{"passed":false}')
            with self.assertRaisesRegex(ValueError,"development gate failed"):
                p.check_dev(path)


if __name__=="__main__":
    unittest.main()
