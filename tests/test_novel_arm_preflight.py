import unittest
import numpy as np
from robot_grasp.robots import novel_arm_preflight as n
from robot_grasp.vision import novel_depth_proposals as v


class NovelArmPreflightTests(unittest.TestCase):
    def test_identity_splits(self):
        old={i.dimensions_mm for i in v.DEV_OBJECTS+v.HOLDOUT_OBJECTS}
        dev=set(n.DIMS["dev"])
        test=set(n.DIMS["holdout"])
        self.assertFalse(dev&test or (dev|test)&old or set(n.DEV)&set(n.HOLDOUT))

    def test_compiled_pad_witness(self):
        for arm,expected in (("panda",.0016),("so101",-.001)):
            e=n.PlanTrial(arm,n.fixtures("dev")[0])
            e.reset(5892000)
            w=n.Geometry(e).pad_witness()
            for h,value in ((.010,expected),(.015,expected+.005)):
                self.assertAlmostEqual(min(r["desk_plane_clearance_m"] for r in w if r["tcp_z_m"]==h),value,places=8)

    def test_actual_stock_joint_prefix(self):
        for arm in n.ROBOTS:
            e=n.PlanTrial(arm,n.fixtures("dev")[1])
            e.reset(5892000)
            e.candidate=dict(xy_m=[.39,-.12],yaw_deg=0.,tcp_z_guess_m=.018)
            prefix=list(n.islice(e.plan(),2))
            self.assertEqual([p[0] for p in prefix],["approach","lower"])
            np.testing.assert_array_equal(prefix[0][1][0],e.config.home)
            np.testing.assert_allclose(prefix[0][1][-1],prefix[1][1][0])
            g=n.Geometry(e)
            t=g.terminal(prefix[1][1][-1],.05,e.candidate)
            self.assertLess(t["position_residual_m"],.000081)
            self.assertGreater(t["closing_axis_abs_dot"],.99999)
            self.assertGreater(t["pad_envelope_gap_m"],.049)

    def test_refused_slots(self):
        a=n.fixtures("dev")[3]
        e=n.PlanTrial("so101",a)
        e.reset(5892000)
        self.assertEqual(n.plan_row(e,a,5892000,0,None)["status"],"no_proposal")
        p=dict(yaw_deg=0.,requested_open_m=.07,width_pass=False)
        self.assertEqual(n.plan_row(e,a,5892000,1,p)["status"],"width_reject")


if __name__=="__main__":
    unittest.main()
