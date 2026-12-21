import unittest
from copy import deepcopy

from robot_grasp.so101 import jaw_only_unload as e


def triplet(trigger=True):
    event = {"t": .060}
    signal = {"tick": 40, "prefix": "same", "prior": {"desk_after_air": event}}
    shared = dict(action=[0.] * 4, horizon=120, events={"desk_after_air": event},
                  alarms={str(e.DELAY): signal} if trigger else {}, arm_digest="stock-arm",
                  jaw_digest="stock-jaw", digest="stock", terminal=[0.], success=False,
                  strict=False, stop=None, applied=None)
    a, b, c = deepcopy(shared), deepcopy(shared), deepcopy(shared)
    if trigger:
        b.update(arm_digest="frozen-arm", jaw_digest="unload", stop=40, applied=41)
        c.update(jaw_digest="unload", stop=40, applied=42)
    return a, b, c


class JawOnlyTests(unittest.TestCase):
    def test_distinct_arm_same_jaw(self):
        a, b, c = triplet()
        e.validate_pair(a, b, c)
        c["jaw_digest"] = "accidental-release"
        with self.assertRaisesRegex(ValueError, "command policy"):
            e.validate_pair(a, b, c)

    def test_only_jaw_must_preserve_arm_path(self):
        a, b, c = triplet()
        c["arm_digest"] = "moved"
        with self.assertRaisesRegex(ValueError, "command policy"):
            e.validate_pair(a, b, c)

    def test_before_alert_prefix_and_events_must_match(self):
        a, b, c = triplet()
        b["alarms"][str(e.DELAY)]["prefix"] = "early-effect"
        with self.assertRaisesRegex(ValueError, "prefix"):
            e.validate_pair(a, b, c)
        a, b, c = triplet()
        c["events"].clear()
        with self.assertRaisesRegex(ValueError, "Prior event"):
            e.validate_pair(a, b, c)

    def test_no_alert_no_effect(self):
        a, b, c = triplet(False)
        e.validate_pair(a, b, c)
        c["digest"] = "effect-without-alert"
        with self.assertRaisesRegex(ValueError, "No-alarm"):
            e.validate_pair(a, b, c)

    def test_paired_interval_has_direction_and_counts(self):
        z = e.paired_interval([1, 1, 1, 0])
        self.assertEqual((z["improved"], z["worsened"],z["difference"]), (3, 0, .75))
        self.assertEqual(z["interval95"], [.25, 1.])

    def test_old_diagnostics_not_in_test(self):
        self.assertTrue(set(e.cases("diagnostic")["mug"]).isdisjoint(e.cases("test")["mug"]))
        self.assertEqual(sum(len(s)*len(e.modes(i,"test")) for i,s in e.cases("test").items()),288)


if __name__ == "__main__":
    unittest.main()
