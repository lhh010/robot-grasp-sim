from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from robot_grasp.so101 import pulse_direction as d


class Capture:
    def step_capture(self, q, qd, effort):
        self.applied.append(self.d.xfrc_applied[0].copy())
        self.d.time += .002


class FakeDirection(d.Direction, Capture):
    def __init__(self, direction):
        self.d = SimpleNamespace(xfrc_applied=np.zeros((1, 6)), time=0.)
        self.body = self.carry_step = self.pulse_steps = 0
        self.pulse_tick = None
        self.direction = direction
        self.applied = []


class DirectionTests(unittest.TestCase):
    def test_sign_axis_no_torque_and_exact_duration(self):
        expected = {"zero": (0, 0, 0), "down": (0, 0, -.45), "pos_x": (.45, 0, 0), "neg_x": (-.45, 0, 0)}
        for name, vector in expected.items():
            with self.subTest(direction=name):
                x = FakeDirection(name)
                x.phase = "lift"
                for _ in range(100):
                    x.step_capture(None, None, None)
                x.phase = "carry"
                for _ in range(450):
                    x.step_capture(None, None, None)
                x.phase = "place"
                x.step_capture(None, None, None)
                a = np.array(x.applied)
                if name == "zero":
                    self.assertIsNone(x.pulse_tick)
                    self.assertEqual(x.pulse_steps, 0)
                else:
                    self.assertEqual(x.pulse_tick, 430)
                    self.assertEqual(x.pulse_steps, 90)
                np.testing.assert_array_equal(a[:429], 0)
                np.testing.assert_array_equal(a[429:519, :3], np.tile(vector, (90, 1)))
                np.testing.assert_array_equal(a[519:], 0)
                np.testing.assert_array_equal(a[:, 3:], 0)

    def test_pulse_leaving_carry_leaves_no_force(self):
        x = FakeDirection("pos_x")
        x.phase, x.carry_step = "carry", d.START - 1
        x.step_capture(None, None, None)
        x.phase = "place"
        x.step_capture(None, None, None)
        self.assertEqual(x.pulse_steps, 1)
        np.testing.assert_array_equal(x.applied[-1], 0)

    def test_zero_matches_unperturbed_reference(self):
        q, ref = d.Fixed("so101", "mug"), d.p.Rule("so101", "mug")
        q.direction, ref.pressure = "zero", False
        for env in (q, ref):
            env.reset(5701000, True)
            list(env.run(d.p.r.RULE))
        self.assertEqual(q.record(), ref.record())

    def test_all_rows_required(self):
        with self.assertRaisesRegex(ValueError, "factorial"):
            d.analyze([], "dev")
        with self.assertRaisesRegex(ValueError, "regression"):
            d.regression([])

    def test_pre_pulse_alarm_and_loss_not_counted_as_causal_warning(self):
        seed, rows = 5701000, []
        for mode in d.MODES:
            for direction, force in d.FORCES.items():
                exposed = bool(sum(abs(v) for v in force))
                after = direction in ("down", "pos_x")
                loss = 125 if after else 90 if direction == "neg_x" else None
                e = {"both_off": {"onset": {"t": loss * .002}}} if loss is not None else {}
                rows.append(dict(seed=seed, mode=mode, direction=direction, force_N=list(force),
                                 strict=not exposed, collision=False, reason="ok", events=e,
                                 pulse_tick=100 if exposed else None, last_tick=140, pulse_steps=40 if exposed else 0,
                                 item="mug", start=[0, 0], yaw=0, pose_error_m_deg=[0, 0]))
        def replay(row):
            t = 95 if row["direction"] == "down" else 100
            alerts = dict.fromkeys(d.p.SIGNALS, t)
            return d.p.label(row), {20: [alerts, alerts]}
        with (patch.dict(d.SEEDS, {"dev": (seed,)}), patch.object(d.p, "per_case", replay)):
            report = d.analyze(rows, "dev")
        w = report["warnings"]
        self.assertEqual(w["down"]["rule"]["40"]["force"]["post_pulse_target_timely_both"], 1)
        self.assertEqual(w["down"]["rule"]["40"]["force"]["after_start_timely_both"], 0)
        self.assertEqual(w["pos_x"]["rule"]["40"]["force"]["after_start_timely_both"], 1)
        self.assertEqual(report["scores"]["neg_x"]["rule"]["loss_before"], 1)
        self.assertEqual(report["scores"]["neg_x"]["rule"]["loss_after"], 0)


if __name__ == "__main__":
    unittest.main()
