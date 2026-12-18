import unittest

from robot_grasp.so101.hover_reachability import cases, run_case


class HoverReachabilityTests(unittest.TestCase):
    def test_known_bottle_failure_and_recovery(self):
        nominal, lower, slower = run_case(("ordinary", 4500101, "bottle"))
        self.assertEqual((nominal["reason"], nominal["final_ik_stage"]), ("IK", "approach"))
        self.assertEqual(lower["selected_hover_m"], .149)
        self.assertEqual(lower["first_collision_stage"], "carry")
        self.assertTrue(lower["carry_object_desk"])
        self.assertTrue(slower["success"])
        self.assertFalse(slower["collision"])
        self.assertFalse(slower["carry_object_desk"])
        self.assertEqual(slower["command"], nominal["command"])

    def test_already_reachable_scene_is_unchanged(self):
        rows = run_case(("ordinary", 4500100, "bottle"))
        self.assertTrue(rows[0]["success"])
        outcomes = [{k: v for k, v in r.items() if k != "policy"} for r in rows]
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(outcomes[0], outcomes[2])

    def test_split_is_disjoint(self):
        development, holdout = [cases(k) for k in ("development", "holdout")]
        self.assertEqual(len(development), 60)
        self.assertEqual(len(holdout), 200)
        self.assertTrue({seed for _, seed, _ in development}.isdisjoint(
            {seed for _, seed, _ in holdout}))
