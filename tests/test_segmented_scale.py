import unittest
import numpy as np

from robot_grasp.so101 import segmented_scale as s


class TestCells(unittest.TestCase):
    def test_grid_ownership(self):
        x,y = s.v.CAM[:2]
        contacts = [[[x,y,135.,1],[x+.045,y,20.,0],[x-.060,y,10.,1]]]*800
        grid,target,full = s.packets(contacts,8)
        np.testing.assert_allclose(full,145)
        mask = s.cells([[-16,-16],[16,16]],[0,0],8)
        np.testing.assert_allclose(grid[:,mask].sum(1),135)
        np.testing.assert_allclose(grid.sum((1,2)),155)
        np.testing.assert_allclose(target.sum((1,2)),135)
        for p in contacts[0]:
            p[-1] = 1-p[-1]
        np.testing.assert_array_equal(grid,s.packets(contacts,8)[0])

    def test_missing_data(self):
        self.assertIsNone(s.cells(None,[0,0],4))
        self.assertIsNone(s.cells([[-49,-1],[1,1]],[0,0],8))
        self.assertIsNone(s.component(np.full((320,320),s.v.CAM[2])))
        with self.assertRaises(ValueError):
            s.packets([[]]*799,8)

    def test_matching(self):
        self.assertEqual(len(set(s.jobs("dev"))),72)
        self.assertEqual(len(set(s.jobs("holdout"))),360)
        with self.assertRaises(ValueError):
            s.analyze([],"dev")

    def test_empty_packets(self):
        g,t,f = s.packets([[]]*800,4)
        self.assertEqual(g.shape,(80,4,4))
        self.assertEqual(g.sum()+t.sum()+f.sum(),0)

    def test_connected_target(self):
        im = np.full((320,320),s.v.CAM[2])
        im[140:180,140:180] -= .035
        a = s.component(im)
        im[140:180,200:230] -= .02
        np.testing.assert_array_equal(a,s.component(im))
        im[150,180:200] -= .02
        self.assertGreater(s.component(im)[1,0],a[1,0])
