import json
import lzma
import unittest
from unittest.mock import patch
import numpy as np

from robot_grasp.so101 import planar_pusher as p


class PlanarPusherTests(unittest.TestCase):
    def test_paired_cohorts(self):
        for split, count in (("dev", 48), ("holdout", 144)):
            jobs=p.jobs(split)
            self.assertEqual(len(jobs),count*3)
            self.assertEqual(len({j[:-1] for j in jobs}), count)
            for i in range(0,len(jobs),3):
                self.assertEqual([j[-1] for j in jobs[i:i+3]],list(p.ARMS))
                self.assertEqual(len({j[:-1] for j in jobs[i:i+3]}),1)
        self.assertFalse(set(p.SEEDS["dev"]) & set(p.SEEDS["holdout"]))

    def test_geometry(self):
        a,*_=p.bench(p.jobs("dev")[0])
        b,*_=p.bench(p.jobs("dev")[1])
        self.assertEqual(a.geom("pusher").type[0],p.mj.mjtGeom.mjGEOM_SPHERE)
        self.assertEqual(b.geom("pusher").type[0],p.mj.mjtGeom.mjGEOM_BOX)
        np.testing.assert_allclose(b.geom("pusher").size,[.006,.004,.004])
        np.testing.assert_allclose(a.qpos0,b.qpos0)

    def test_no_observed_room(self):
        row=json.loads(lzma.decompress((p.ROOT/"smoke-raw.xz").read_bytes()))
        with patch.object(p.t.c,"mask_for",return_value=None):
            self.assertEqual(p.choose_path(row["before"]["depth"],[],[0.,1.]),(None,0))

    def test_projected_largest_first(self):
        row=json.loads(lzma.decompress((p.ROOT/"smoke-raw.xz").read_bytes()))
        with patch.object(p.t.c,"mask_for",return_value=np.ones((16,16))):
            self.assertEqual(p.choose_path(row["before"]["depth"],[],[0.,1.]),(1,52))

    def test_physical_smoke(self):
        row=json.loads(lzma.decompress((p.ROOT/"smoke-raw.xz").read_bytes()))
        result=json.loads((p.ROOT/"smoke.json").read_bytes())
        self.assertEqual(result["arm"],"plane")
        self.assertEqual(row["command_mm"],70)
        self.assertGreater(sum(z[0]>0 for z in row["trace"]),0)
        self.assertEqual(result["pusher_target_steps"],0)
        self.assertEqual(result["post_contact_steps"],0)
        self.assertEqual(result["post_external"],0)
        self.assertEqual(len(row["before"]["contacts"]),800)
        self.assertEqual(len(row["after"]["contacts"]),800)

    def test_unknown_rotation_bound(self):
        d=np.array([[0.,0.],[50.,0.]])
        c=np.array([(8*50+155*6)/163,0])
        self.assertTrue(p.a.solve([163,163],d,c,True)["protected"])
        self.assertIsNone(p.upper_mass([163,163],d,c,True)["vote"])
        self.assertIsNone(p.upper_mass([163,163],d,c,False)["vote"])

    def test_missing_observation(self):
        self.assertIsNone(p.upper_mass([None,163],np.array([[0.,0.],[50.,0.]]),np.array([8.,0.]),True)["vote"])

    def test_failed_gate_refusal(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)
            (r/"dev").mkdir()
            (r/"dev/summary.json").write_text('{"passed":false}')
            with self.assertRaisesRegex(ValueError,"development gate failed"):
                p.check_dev(r)


if __name__=="__main__":
    unittest.main()
