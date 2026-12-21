import unittest

import numpy as np

from robot_grasp.so101 import stage_height as h


class StageHeightTests(unittest.TestCase):
    def test_preserves_stock_when_valid(self):
        nominal = [("approach", np.zeros((2, 5)))]
        for mode in h.POLICIES:
            r, trace = h.choose(mode, lambda z: (nominal, {"h": z}))
            self.assertIs(r, nominal)
            self.assertEqual(trace, [{"h": h.NOMINAL}])

    def test_lift_only_never_falls_through_to_lower_hover(self):
        def lookup(z):
            return None, {"failure": {"stage": "lift" if z == h.NOMINAL else "carry"}, "h": z}
        r, trace = h.choose("phase", lookup)
        self.assertIsNone(r)
        self.assertEqual([m["h"] for m in trace], [h.NOMINAL]+[(.159, z) for z in h.old.HEIGHTS])
        self.assertEqual([m["failure"]["stage"] for m in trace], ["lift", "carry", "carry", "carry"])

    def test_both_uses_highest_possible_complete_plan(self):
        def lookup(z):
            plan = [] if z[0] != .139 else [object()]
            return plan, {"failure": {"stage": "approach"} if not plan else None, "h": z}
        out, ts = h.choose("both", lookup)
        self.assertTrue(out)
        self.assertEqual([m["h"] for m in ts], [h.NOMINAL, (.149, .149), (.139, .139)])

    def test_noneligible_failure_does_not_replan(self):
        for mode in h.POLICIES:
            _, ts = h.choose(mode, lambda z: (None, {"failure": {"stage": "lower"}}))
            self.assertEqual(len(ts), 1)

    def test_disjoint_edge_quotas_and_no_physics(self):
        raw = [dict(seed=i, plan={"failure": {"stage": st}}) for i, st in enumerate(
            ["approach", "lift", "carry"] * 15)]
        manifest = h.lock_edge(raw)
        self.assertEqual([x["seed"] for x in manifest if x["selected"]],
                         [i for i in range(24) if i%3 != 2])
        self.assertEqual(h.lock_edge(manifest), manifest)

    def test_plan_hash_covers_stage_and_command_series(self):
        a = [("lift", np.zeros((3, 5)))]
        b = [("carry", a[0][1])]
        c = [("lift", np.ones((3, 5)))]
        self.assertEqual(h.plan_digest(a), h.plan_digest([("lift", a[0][1].copy())]))
        self.assertEqual(len(set(map(h.plan_digest, (a,b,c)))), 3)


if __name__ == "__main__":
    unittest.main()
