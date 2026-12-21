import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from robot_grasp.so101 import mixed_pulse as m


class Capture:
    def step_capture(self, *args):
        self.applied.append(float(self.d.xfrc_applied[0, 2]))
        self.d.time += .002


class Pulse(m.Pulse, Capture):
    def __init__(self, condition):
        self.condition = condition
        self.carry_step = self.pulse_steps = self.body = 0
        self.pulse_tick = None
        self.applied = []
        self.d = SimpleNamespace(xfrc_applied=np.zeros((1, 6)), time=0.0)


class MixedPulseTests(unittest.TestCase):
    def test_exact_start_duration_and_phase_isolation(self):
        for start in (150, 330):
            q = Pulse((30, start))
            q.phase = "lift"
            for _ in range(100):
                q.step_capture(None, None, None)
            q.phase = "carry"
            for _ in range(start + m.DURATION + 1):
                q.step_capture(None, None, None)
            q.phase = "place"
            q.step_capture(None, None, None)
            self.assertEqual(q.pulse_tick, 100 + start)
            self.assertEqual(q.pulse_steps, 90)
            self.assertEqual(q.applied, [0] * (99 + start) + [-.30] * 90 + [0] * 3)

    def test_pulse_ends_at_leaving_carry(self):
        q = Pulse((45, 1))
        q.phase = "carry"
        q.step_capture(None, None, None)
        q.phase = "place"
        q.step_capture(None, None, None)
        self.assertEqual(q.applied, [-.45, 0])
        self.assertEqual(q.pulse_steps, 1)

    def test_zero_reproduces_unperturbed_reference(self):
        seed = 5691000
        q, baseline = m.Rule("so101", "mug"), m.p.Rule("so101", "mug")
        q.condition, baseline.pressure = (0, 0), False
        for env in (q, baseline):
            env.reset(seed, True)
            list(env.run(m.p.r.RULE))
        self.assertEqual(q.record(), baseline.record())

    def test_factorial_cannot_drop_a_row(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            m.analyze([], "holdout")

    def test_pre_pulse_chance_alert_not_credited_since_pulse(self):
        rows = []
        seed = m.SEEDS["dev"][0]
        for mode in m.MODES:
            for dose, start in m.CONDITIONS:
                rows.append(dict(seed=seed, mode=mode, dose=dose, start_step=start,
                                 start=[0, 0], yaw=0, pose_error_m_deg=[0, 0], strict=not dose,
                                 collision=False, reason="", pulse_tick=90 if dose else None,
                                 last_tick=100, pulse_steps=11 if dose else 0))
        def replay(row):
            phase = dict.fromkeys(m.p.SIGNALS, 75)
            return (110 if row["dose"] else None, 120, None), {20: [phase, phase]}
        def label(row):
            return (110 if row["dose"] else None, 120, None)
        with (patch.dict(m.SEEDS, {"dev": (seed,)}), patch.object(m.p, "per_case", replay),
              patch.object(m.p, "label", label)):
            result = m.analyze(rows, "dev")
        cell = result["alerts"]["rule"]["15@150"]["40"]["force"]
        self.assertEqual((cell["exposed_timely_both"], cell["since_pulse_timely_both"]), (1, 0))
        self.assertEqual(result["scores"]["rule"]["15@150"]["new_loss"], 1)


if __name__ == "__main__":
    unittest.main()
