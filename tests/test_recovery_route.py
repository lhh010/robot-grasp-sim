import unittest
from types import SimpleNamespace
from robot_grasp.so101 import recovery_route as r


class RecoveryRouteTests(unittest.TestCase):
    def gate(self, restricted, decision="retry", status="box"):
        g = r.RouteGate(restricted)
        o = r.fresh.Observer(None,None,None,None,"retry")
        o.authorized = decision in ("first","retry")
        o.audit = {"decision":decision, "result":{"fit":[status,None]}}
        g.observer = o
        return g

    def test_recovered_no_original_bypasses_extra_and_cannot_actuate(self):
        g = self.gate(True)
        planned = []
        def plan(*a): planned.append(a); return {"viable":"extra"}, {"viable":"path"}
        self.assertEqual(g.plan(plan,None,None,None,None,r.yaw.YAW), ({},{}))
        self.assertFalse(planned)
        self.assertEqual(g.skipped_extra,1)
        self.assertEqual(g.lane(lambda *a: "no run",None,None,None,None,None,"baseline",None,{},{}),"no run")
        self.assertEqual(g.lanes[-1]["category"],"route_refused")
        steps=[]
        with self.assertRaises(RuntimeError): g.step(lambda:steps.append(1))
        self.assertFalse(steps)

    def test_no_fault_and_unrestricted_keep_extra(self):
        for g in (self.gate(True,"first"),self.gate(False)):
            self.assertEqual(g.plan(lambda *a: ("candidate","path"),None,None,None,None,r.yaw.YAW),("candidate","path"))
            self.assertEqual(g.skipped_extra,0)
            self.assertEqual(g.lane(lambda *a:g.step(lambda:"moved"),None,None,None,None,None,"extension","0,15",{"0,15":{"yaw_deg":15}},{}),"moved")
            self.assertEqual(g.lanes[-1]["steps"],1)

    def test_direct_empty_permitted_only_inside_lane(self):
        g = self.gate(True,status="empty")
        self.assertEqual(g.lane(lambda *a:g.step(lambda:"moved"),None,None,None,None,None,"baseline","0,0",{},{}),"moved")
        self.assertEqual(g.lanes[-1]["category"],"empty_direct")
        self.assertFalse(g.allowed)
        with self.assertRaises(RuntimeError): g.step(lambda:None)

    def test_extra_cannot_leak_into_recovered_lane(self):
        g=self.gate(True)
        with self.assertRaises(RuntimeError):
            g.lane(lambda *a:self.fail("unauthorized route called"),None,None,None,None,None,"extension","0,15",{"0,15":{"yaw_deg":15}},{})

    def test_persistent_no_motion_and_seed_cohort(self):
        g=self.gate(True,"refused retry","unknown")
        with self.assertRaises(RuntimeError): g.step(lambda:self.fail("motion"))
        self.assertFalse(set(r.SEEDS["dev"]) & set(r.SEEDS["holdout"]))
        self.assertFalse(set(sum(r.SEEDS.values(),())) & set(sum(r.fresh.SEEDS.values(),())))
        with self.assertRaises(ValueError): r.summary([],"dev")
