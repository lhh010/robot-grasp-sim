import unittest
from unittest.mock import patch

import numpy as np

from robot_grasp.so101.mug_rim_contact import RIM_MM, TARGET, RimTrace, reduce_rim, run_case


def contact(jaw, z, geom="wall", region="body", load=.001):
    return (jaw, region, load, 1, geom, (0.,0.,z))


class RimContactTest(unittest.TestCase):
    def test_loaded_upper_band_on_both_fingers(self):
        frame = [contact(0,14.), contact(1,15.), contact(0,13.,load=.0001)]
        self.assertTrue(reduce_rim([frame]*30)["verified_rim"])

    def test_bottom_and_handle_not_rim(self):
        frame = [contact(0,20.,"cube_geom"), contact(1,20.,region="handle")]
        self.assertEqual(reduce_rim([frame]*30)["rim_fraction"], [0.,0.])

    def test_loaded_contact_is_not_just_touch_or_alternating(self):
        frame = [contact(0,20.), contact(0,12.,load=.004), contact(1,20.)]
        self.assertFalse(reduce_rim([frame]*30)["verified_rim"])
        staggered = [[contact(0,20.)],[contact(1,20.)]]*15
        trace = reduce_rim(staggered)
        self.assertEqual(trace["rim_fraction"], [1.,1.])
        self.assertEqual(trace["simultaneous_rim_frames"],0)
        self.assertFalse(trace["verified_rim"])

    def test_sparse_window_cannot_verify(self):
        frame = [contact(0,20.),contact(1,20.)]
        self.assertFalse(reduce_rim([frame]*29)["verified_rim"])

    def test_real_planner_places_at_pick_plus_clearance(self):
        trial = RimTrace(TARGET,"mug")
        trial.reset(5020100)
        trial.height = RIM_MM
        trial.action = (0.,.021,.45,0.)
        targets = []
        def solve(pt, heading, q):
            targets.append(pt)
            return np.asarray(q)
        with patch.object(trial.arm,"solve",side_effect=solve):
            last = {}
            for name,_ in trial.plan():
                last[name] = targets[-1][2]
        for name in ("close","release","place"):
            self.assertAlmostEqual(last[name], .042 if name=="close" else .049)

    def test_body_and_rim_labels_and_event_order(self):
        body,rim = run_case((5020101,(0,RIM_MM)))
        self.assertTrue(body["clean_upright"])
        self.assertFalse(body["contact"]["verified_rim"])
        self.assertTrue(rim["contact"]["verified_rim"])
        self.assertFalse(rim["verified_rim_and_upright"])
        self.assertAlmostEqual(rim["requested_waypoints_mm"]["release"],49.)
        e = rim["events"]
        loss = e["first_sustained_bilateral_loss"]
        self.assertGreater(loss["bottom_clearance_mm"],90.)
        self.assertLess(loss["t_s"],e["first_loaded_desk_since_carry"]["t_s"])
        self.assertLess(e["first_loaded_desk_since_carry"]["t_s"],e["damage_flag_seen"]["t_s"])
        self.assertNotIn("opening",e)


if __name__ == "__main__":
    unittest.main()
