import unittest
import numpy as np
from robot_grasp.so101 import terminal_yaw as p


def row(mm,yaw,terminal,box,cup):
    s={k:{"box":[box],"cup":[cup]} for k in ("approach","lower")}
    return dict(offset_mm=mm,yaw_deg=yaw,terminal={"minimum":terminal},sweep=s)


class TerminalTests(unittest.TestCase):
    def test_terminal_collision_cannot_pass(self):
        self.assertFalse(p.eligible(row(3,5,-.1,10,10)))
        self.assertFalse(p.eligible(row(3,5,.99,10,10)))
        self.assertTrue(p.eligible(row(3,5,1,1,1)))

    def test_extra_zero_requires_cup_gate(self):
        r=row(0,0,2,2,.5)
        self.assertTrue(p.eligible(r))
        self.assertFalse(p.eligible(r,True))

    def test_preserve_old_rank_and_no_missing_path(self):
        r={"first":row(3,5,2,2,5),"best":row(3,-5,3,3,1.2),"large":row(5,0,8,8,8)}
        self.assertEqual([k for k,_ in p.choose(r)],["best","first","large"])
        self.assertFalse(p.eligible({"offset_mm":0,"yaw_deg":0,"ik":"IK"}))

    def test_static_scan_noncontaminating_and_matches_old(self):
        c=next(c for c in p.old.CASES if c.name=="left_near_square")
        env=p.wrist.make_scene(c);p.vision.set_fixture(env,c.scene,5710100)
        box=p.old.true_box(env)
        est=type("Pose",(),{"x_m":env.start[0],"y_m":env.start[1],"yaw_deg":env.yaw})()
        scratch=p.gap.scratch_fixture(box,est)
        q=scratch.d.qpos[:scratch.arm.n].copy()
        snapshot=scratch.d.qpos.copy()
        paths=[("approach",np.array([q,q])),("lower",np.array([q,q])),("close",np.array([q,q]))]
        ck=p.Check(scratch);end=ck.end(paths);sweep=ck.sweep(paths)
        old=p.gap.check_path(scratch,paths,p.W)
        self.assertAlmostEqual(end["minimum"],old["box_close_mm"],places=9)
        self.assertAlmostEqual(p.mini({"sweep":sweep},"box"),old["box_open_mm"],places=9)
        np.testing.assert_array_equal(snapshot,scratch.d.qpos)
        self.assertEqual(len(end["widths"]),8)

if __name__=="__main__": unittest.main()
