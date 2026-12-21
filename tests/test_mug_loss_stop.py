import unittest

from robot_grasp.so101 import mug_loss_shadow as shadow
from robot_grasp.so101.mug_loss_stop import Detector, unload


class LossStopTests(unittest.TestCase):
    def test_detector_agrees_with_shadow_on_delay(self):
        # Armed in lift, unloaded in carry. Require two arriving low observations.
        entries = [(3, 0)] * 30 + [(0, 1)] * 55
        stream = [stage << 14 | mask << 12 for mask, stage in entries]
        for delay in (0, 30):
            d = Detector(delay)
            triggers = [t for t, p in enumerate(entries) if d.update(t, p)]
            self.assertEqual(triggers, [40 + delay])
            self.assertEqual(triggers[0], shadow.alarms(0, stream, 0, delay, False)["load"])

    def test_never_arm_after_place_starts(self):
        d = Detector(0)
        self.assertFalse(any(d.update(t, (3 if t < 30 else 0, 2)) for t in range(100)))

    def test_transient_and_single_jaw_do_not_count(self):
        d = Detector(0)
        marks = [3, 3, 0, 1, 0, 3, 2, 0, 3, 0]
        self.assertFalse(any(d.update(t, (marks[t//10], 1)) for t in range(100)))

    def test_unload_bounded_and_does_not_reverse(self):
        self.assertEqual([unload(-.4, t) for t in (0, 25, 50, 100)], [-.4, -.2, 0., 0.])


if __name__ == "__main__":
    unittest.main()
