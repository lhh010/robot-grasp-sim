import json
import unittest

from robot_grasp.so101 import plate_readout, table_scale


CALIB = [0., 200., 100.]


def packets(a=135., b=135.):
    return [(step, step + 21, [a, b] * 5) for step in range(210, 401, 10)]


class PlateReadoutTests(unittest.TestCase):
    def test_same_scale_threshold_and_inclusive_lane_limit(self):
        for a, b, expected in ((138, 142, True), (139, 143, False), (145, 145, False)):
            vote = plate_readout.decide(packets(a, b), CALIB, 421)
            self.assertIs(vote["light"], expected)
            self.assertEqual(vote["lanes_g"], [a, b])
            self.assertEqual(vote["estimate"], (a + b) / 2.)
            self.assertEqual(vote["reason"], "valid")

    def test_disagreement_checked_in_grams_on_either_lane(self):
        for a, b in ((115, 135), (135, 115), (135, 139.1)):
            # 4.1 g at gain .95 differs by only 3.895 raw units.
            row = packets(10 + .95 * a, 10 + .95 * b)
            vote = plate_readout.decide(row, [10, 200, 105], 421)
            self.assertIsNone(vote["light"])
            self.assertEqual(vote["reason"], "disagreement")

    def test_unstable_lane_vetoes_stable_mean(self):
        samples = packets(125, 135)[:10] + packets(145, 135)[10:]
        vote = plate_readout.decide(samples, CALIB, 421)
        self.assertEqual(vote["reason"], "lane_invalid")
        self.assertEqual(vote["lanes_g"], [None, 135])
        self.assertIsNone(vote["light"])

    def test_clock_and_packet_budget(self):
        samples = [(200, 221, None), *packets(), (410, 431, None)]
        self.assertIsNone(plate_readout.decide(samples, CALIB, 420)["light"])
        self.assertIs(plate_readout.decide(samples, CALIB, 421)["light"], True)
        self.assertEqual(plate_readout.decide([], CALIB, 421)["reason"], "missing")
        off_grid = [(s, s+21, [135.] * 10) for s in range(201, 221)]
        self.assertIsNone(plate_readout.decide(off_grid, CALIB, 421)["light"])
        repeated = packets()[:-1] + packets()[:1]
        self.assertIsNone(plate_readout.decide(repeated, CALIB, 421)["light"])

    def test_bad_records_fail_closed_and_remain_serializable(self):
        bad = (None, [1.] * 9, [1.] * 11, [[1.]] * 10, [float("nan")] * 10,
               [float("inf")] * 10, ["0"] * 10)
        for values in bad:
            samples = packets() + [(410, 431, values)]
            vote = plate_readout.decide(samples, CALIB, 500)
            self.assertIsNone(vote["light"])
            self.assertEqual(vote["reason"], "malformed")
            json.dumps(vote, allow_nan=False)
        for calib in (None, [0, 200], [0, 200, 110], [0, float("nan"), 100]):
            self.assertIsNone(plate_readout.decide(packets(), calib, 421)["light"])

    def test_identical_lanes_replay_original_noisy_scale(self):
        row = dict(args=("dev", "box", 52, 58, 4800, 145, 1.), scale=[145.] * 80)
        for stream in ("nominal", "stress", "missing", "bad_cal"):
            samples, calib = table_scale.sample(row, stream)
            repeated = [(s, a, [v] * 10) for s, a, v in samples]
            old = table_scale.decide(samples, calib, 800)
            new = plate_readout.decide(repeated, calib, 800)
            for key in ("n", "reason", "light"):
                self.assertEqual(old[key], new[key])
            for key in ("raw", "estimate"):
                self.assertAlmostEqual(old[key], new[key])
            for lane in new["lanes_g"]:
                self.assertAlmostEqual(old["estimate"], lane)


if __name__ == "__main__":
    unittest.main()
