from pathlib import Path
import unittest

import mujoco as mj
import numpy as np

from robot_grasp.robots import single_shape as s

support = s.p.pick.support


class SingleShapeTests(unittest.TestCase):
    def test_exact_cylinder_support(self):
        cylinder = support.Cylinder(.015,.026)
        for angle in (0,10,45,90,180):
            a = np.deg2rad(angle)
            sn,cs = np.sin(a),np.cos(a)
            r = [[cs,0,sn],[0,1,0],[-sn,0,cs]]
            z = .015*abs(sn)+.026*abs(cs)
            result = support.pose_metrics(np.array([0.,0.,z]),r,cylinder,0.)
            self.assertAlmostEqual(result["clearance_m"],0.)
            self.assertAlmostEqual(result["tilt_deg"],angle)

    def test_physical_geometry_and_inertia(self):
        item = s.p.pick.vision.Fixture("probe","cylinder",(30,30,52))
        trial = s.m.d.Trial("so101",item)
        self.assertEqual(trial.m.geom_type[trial.object_geom],mj.mjtGeom.mjGEOM_CYLINDER)
        trial.configure(.09,1.)
        radial = .09*(3*.015**2+.052**2)/12
        np.testing.assert_allclose(trial.m.body_inertia[trial.body],[radial,radial,.09*.015**2/2])
        with self.assertRaises(ValueError):
            support.sample(trial.m,trial.d,body=trial.body,geom=trial.object_geom,desk=trial.desk,box=support.CUBE)

    def test_speed_bound(self):
        item = s.p.pick.vision.Fixture("probe","cylinder",(30,30,40))
        self.assertAlmostEqual(s.p.pick.surface_speed_bound(item,[.0002,0,0,.02,0,0]),.0007)
        self.assertGreater(s.p.pick.surface_speed_bound(item,[.0002,0,0,.04,0,0]),.001)

    def test_split(self):
        for table in (s.DIMS,s.SEEDS):
            self.assertTrue(set(table["dev"]).isdisjoint(table["holdout"]))
        self.assertEqual(s.frozen()["combined"]["gate"],.01)

    def test_shape_identity(self):
        root = Path("experiments/single_shape/dev")
        for shape in s.SHAPES:
            rows = s.p.cal.load(root/shape)
            s.validate(rows,"dev",shape)
            with self.assertRaises(ValueError):
                s.validate(rows,"dev","box" if shape=="cylinder" else "cylinder")
