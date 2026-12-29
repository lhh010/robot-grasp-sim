import unittest
import numpy as np
from pathlib import Path

from robot_grasp.so101 import normal_release_motion as r


class NormalReleaseMotionTests(unittest.TestCase):
    def assert_summary(self,actual,expected,path=()):
        # Cross-platform arccos rounding affects only angle diagnostics.
        if actual==expected:
            return
        if isinstance(expected,dict):
            self.assertEqual(actual.keys(),expected.keys(),path)
            for k in expected:
                self.assert_summary(actual[k],expected[k],path+(k,))
        elif isinstance(expected,list):
            self.assertEqual(len(actual),len(expected),path)
            for i,(a,b) in enumerate(zip(actual,expected)):
                self.assert_summary(a,b,path+(i,))
        elif ("rotation_deg" in path and isinstance(expected,float)
              and isinstance(actual,float)):
            self.assertAlmostEqual(actual,expected,delta=1e-14,msg=path)
        else:
            self.assertEqual(actual,expected,path)

    def test_rotation_tolerance_is_local(self):
        self.assert_summary({"rotation_deg":1.+1e-15},{"rotation_deg":1.})
        for k,d in (("rotation_deg",1e-10),("rise_mm",1e-15),("collision",1.)):
            with self.assertRaises(AssertionError):
                self.assert_summary({k:1.+d},{k:1.})

    def test_eligibility_includes_earlier_stop_but_not_alarm(self):
        base=dict(released=False,intervention=dict(abort=None),stop=True)
        self.assertTrue(r.eligible(base))
        self.assertFalse(r.eligible(dict(base,released=True)))
        self.assertFalse(r.eligible(dict(base,intervention=dict(abort={}))))
        self.assertEqual(len(r.jobs("dev")),96)
        self.assertEqual(len(r.jobs("holdout")),720)
        self.assertTrue(set(r.jobs("dev")).isdisjoint(r.jobs("holdout")))

    def test_first_sustained_and_recontact(self):
        self.assertEqual(r.timing([False,True,False,True,True]),
                         dict(first_ms=2,sustained_ms=6,recontact=True))
        self.assertEqual(r.timing([False,True,False],-2),
                         dict(first_ms=0,sustained_ms=None,recontact=True))
        self.assertEqual(r.timing([False,False]),dict(first_ms=None,sustained_ms=None,recontact=False))

    def test_pose_is_relative_to_cutoff_not_first_contact(self):
        x=[None]*len(r.COLS)
        for k,value in dict(object_after_xyz=[0,0,0],object_solve_xyz=[-.001,0,0],
            object_after_quat=[1,0,0,0],object_solve_quat=[1,0,0,0],
            tool_after_xyz=[0,0,0],tool_solve_xyz=[0,0,0],desk=1).items():
            x[r.I[k]]=value
        y=x.copy();y[r.I["object_solve_xyz"]]=[.002,0,.001];y[r.I["object_after_xyz"]]=[.003,0,.002]
        self.assertAlmostEqual(r.movement([x,y],[1],"solve")["xy_mm"],2)
        self.assertAlmostEqual(r.movement([x,y],[1],"after")["xy_mm"],3)
        self.assertAlmostEqual(r.movement([x,y],[1],"solve")["rise_mm"],1)

    def test_archived_result(self):
        root=Path("experiments/normal_release_motion")
        for split in r.SIZES:
            with self.subTest(split=split):
                path=root/split
                self.assertTrue((path/"summary.json").is_file())
                import json
                rows=r.load(path,split)
                self.assert_summary(r.summarize(rows),json.loads((path/"summary.json").read_text()))
                for row in rows:
                    for lane in row["runs"][1:]:
                        s=lane["motion"]["samples"]
                        for a,b in zip(s,s[1:]):
                            for x,y in (("object_after_xyz","object_solve_xyz"),("tool_after_xyz","tool_solve_xyz"),
                                        ("object_after_quat","object_solve_quat"),("tool_after_quat","tool_solve_quat"),
                                        ("slider_after","slider_before")):
                                np.testing.assert_allclose(a[r.I[x]],b[r.I[y]],atol=1e-10,rtol=0)
