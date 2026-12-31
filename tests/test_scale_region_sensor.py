import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from robot_grasp.so101 import scale_region_sensor as sensor


class ScaleRegionSensorTests(unittest.TestCase):
    def test_closed_edges_and_signed_packet_means(self):
        x, y = sensor.CENTER
        h = sensor.HALF_M
        edges = [[x - h, y - h, 10.], [x + h, y + h, 20.], [x, y, -5.]]
        outside = [[np.nextafter(x - h, -np.inf), y, 15.],
                   [x, np.nextafter(y + h, np.inf), 30.]]
        trace = [edges + outside] + [[]] * 9 + [outside] * 10
        local, full = sensor.region_trace(trace)
        self.assertEqual(local, [2.5, 0.])
        self.assertEqual(full, [7., 45.])

    def test_reject_bad_contact_records(self):
        for trace in ([], [[]] * 9, [[[np.nan, 0., 10.]]] * 10, [[[0., 0., np.inf]]] * 10):
            with self.assertRaises(ValueError):
                sensor.region_trace(trace)

    def test_all_active_desk_contacts_and_both_geom_orders(self):
        model = SimpleNamespace(opt=SimpleNamespace(gravity=np.array([0., 0., -10.])))

        def contact(geom, sign, active=True):
            # Local normal points along +z or -z in world coordinates.
            return SimpleNamespace(geom=geom, efc_address=0 if active else -1,
                                   frame=np.array([[0, 0, sign], [1, 0, 0], [0, sign, 0]]),
                                   pos=[.39, -.12, 0.])

        data = SimpleNamespace(contact=[contact((5, 3), 1), contact((4, 5), -1),
                                        contact((7, 9), 1), contact((5, 8), 1, False)])

        def force(m, d, index, result):
            self.assertIn(index, (0, 1))
            result[:] = [index + 1, .5, .7, 0, 0, 0]

        with patch.object(sensor.mj, "mj_contactForce", force):
            self.assertEqual(sensor.desk_contacts(model, data, 5),
                             [[.39, -.12, 100.], [.39, -.12, 200.]])
            with patch.object(sensor.table_scale, "support", return_value=250.):
                with self.assertRaises(ValueError):
                    sensor.desk_contacts(model, data, 5)
