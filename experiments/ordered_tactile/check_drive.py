"""Measure the common alpha.58–62 actuator prefix without changing commands."""
import numpy as np

from robot_grasp.so101 import tactile_stable_load as s


class DriveProbe(s.Observer):
    def contact_sample(self, phase):
        sample = super().contact_sample(phase)
        if phase in ("close", "lift"):
            i = self.steps-self.planned["lower"]
            expected = .6*min(1., i/180) if phase == "close" else .95
            measured = -self.signs*self.d.qfrc_actuator[self.dofs]
            np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-12)
        return sample


if __name__ == "__main__":
    args = ("dev", "box", 36, 40, 9209000, 135)
    row = s.a.simulate(args, DriveProbe, ("drive95",))
    run = s.a.run_of(row, "drive95")
    s.d.verify(run, run, "drive95")
    print("Confirmed ramp to 0.60 N in close and 0.95 N from first lift step")
