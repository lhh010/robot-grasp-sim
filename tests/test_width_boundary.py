import unittest

import numpy as np

from robot_grasp.so101 import width_boundary as b


class WidthBoundaryTests(unittest.TestCase):
    def candidate(self, raw, expanded):
        request = expanded+b.PAD
        return dict(raw_span_m=raw,pixel_expanded_span_m=expanded,
                    requested_open_m=request,width_pass=request<=b.CAP,yaw_deg=0.)

    def test_inclusive_gate(self):
        edge = b.CAP-b.PAD
        self.assertTrue(b.decompose(self.candidate(.059,edge))["accepted"])
        x = b.decompose(self.candidate(.0599,.0601))
        self.assertFalse(x["accepted"])
        self.assertTrue(x["raw_fits"])
        self.assertAlmostEqual(x["margin_mm"],-.1)
        self.assertFalse(b.decompose(self.candidate(.0601,.061))["raw_fits"])

    def test_corrupt_request(self):
        x = self.candidate(.059,.060)
        x["requested_open_m"] -= .001
        with self.assertRaises(ValueError):
            b.decompose(x)

    def test_empty_foreground(self):
        image = np.full((b.f.vision.PIXELS,)*2,b.f.vision.CAM[2],dtype="<f4")
        r = b.inspect_image(image)
        self.assertEqual(r["status"],"insufficient_foreground")
        self.assertIsNone(r["margin_mm"])

    def test_cohort(self):
        self.assertEqual(len(set(b.jobs("holdout"))),192)
        self.assertFalse(set(b.SEEDS["dev"]) & set(b.SEEDS["holdout"]))
