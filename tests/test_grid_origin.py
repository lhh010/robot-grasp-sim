import unittest
import json
import lzma
import numpy as np
from robot_grasp.so101 import grid_origin as g


class TestOrigin(unittest.TestCase):
    def test_device_archive(self):
        probe = json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes()))
        k = g.SEEDS["dev"][0]
        device = g.hardware(probe,k)
        self.assertEqual(device,json.loads(json.dumps(device,allow_nan=False)))
        self.assertEqual(device,json.loads((g.ROOT/"dev/summary.json").read_bytes())["devices"][str(k)])

    def observations(self):
        return [(x,np.floor((x+52)/6.5),100.) for x in g.positions()]

    def test_intersection(self):
        center,error = np.asarray(g.locate(self.observations()))
        self.assertTrue(np.all(np.abs(center)<=error))
        self.assertTrue(np.all(error<=1.25))

    def test_bad_probe(self):
        data = self.observations()
        x,c,f = data[0]
        for z in ((x,c,None),(x,c,np.nan),(x,c+2,f),(x,c+.5,f),([np.nan,0],c,f)):
            self.assertIsNone(g.locate([z]+data[1:]))
        self.assertIsNone(g.locate(data[1:]))
        self.assertIsNone(g.locate([data[0]]*13))

    def test_boundaries(self):
        self.assertIsNone(g.select_region(np.array([[-48.,-1],[4,4]]),[[0,0],[1.1,1]]))
        self.assertIsNone(g.select_region(np.zeros((2,2)),None))
        box = np.array([[-18,-16],[21,22]])
        np.testing.assert_array_equal(g.select_region(box,[[1,2],[1,1]]),g.s.cells(box,[1,2],16))

    def test_jobs(self):
        self.assertEqual(len(set(g.jobs("holdout"))),360)
        self.assertFalse(set(g.SEEDS["dev"]) & set(g.s.SEEDS["dev"]))
        with self.assertRaises(ValueError):
            g.analyze([], "holdout", [])
