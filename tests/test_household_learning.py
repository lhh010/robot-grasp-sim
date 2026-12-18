"""Fast, headless checks for observation, candidate poses, and split isolation."""
import unittest
import numpy as np

from robot_grasp.household.household_learning import (CLASSES, GROUPS, axial, classify, frames, normalized_shape, observe,
                                pose_row, proposals, select_pose)
from robot_grasp.vision.rgbd import HEIGHT, WIDTH, NoDetection


class HouseholdLearningTests(unittest.TestCase):
    def test_empty_view_does_not_invent_grasp(self):
        with self.assertRaises(NoDetection):
            observe(np.full((HEIGHT,WIDTH), .39))

    def test_depth_only_candidates_and_axis(self):
        v,u=np.mgrid[:HEIGHT,:WIDTH]
        mask=((u-(WIDTH-1)/2)/30)**2+((v-(HEIGHT-1)/2)/15)**2<1
        d=np.where(mask,.351,.39)
        obs=observe(d)
        self.assertLess(abs(obs[3]),1)
        opts=proposals(obs)
        pose=opts[select_pose(opts,{},False)][0]
        det,action=pose_row(pose,"unknown")
        yaw=np.deg2rad(det.yaw)
        reconstructed = np.array([det.x,det.y])+action["offset"]*np.array([np.cos(yaw),np.sin(yaw)])
        np.testing.assert_allclose(reconstructed,pose[:2])
        self.assertAlmostEqual(abs(axial(det.yaw+90)-det.yaw),90.)
        self.assertAlmostEqual(.5*det.top+.004,pose[3])
        self.assertEqual(det.shape,"unknown")

    def test_normalized_shape_removes_uniform_scale(self):
        x=np.array([36.,23.,510.,14.,18.,20.,22.,28.,34.,3.,.8,1.7])
        bigger=x*np.array([2.,2.,4.,2.,2.,2.,2.,2.,2.,2.,1.,1.])
        np.testing.assert_allclose(normalized_shape(x),normalized_shape(bigger))

    def test_prototypes_and_splits(self):
        f=np.arange(4,dtype=float)
        w=dict(cm=np.zeros(4),cs=np.ones(4),prototypes=np.stack([f*i for i in range(4)]))
        self.assertEqual(classify(2*f,w),(2,0.))
        self.assertEqual(len(CLASSES),4)
        seeds=[{row[-1] for row in frames(split,8)} for split in GROUPS]
        for i,s in enumerate(seeds):
            for t in seeds[i+1:]:
                self.assertFalse(s&t)
        self.assertFalse(set(GROUPS["train"])&set(GROUPS["test"]))


if __name__ == "__main__":
    unittest.main()
