import unittest
from robot_grasp.so101 import load_discriminant as d


class DiscriminantTests(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(set(d.jobs("holdout"))),240)
        self.assertEqual(len(set(d.jobs("dev"))),48)
        self.assertTrue(set(d.SEEDS["dev"]).isdisjoint(d.SEEDS["holdout"]))
        self.assertTrue(set(d.OBJECTS["dev"]).isdisjoint(d.OBJECTS["holdout"]))

    def test_no_missing_or_label_input(self):
        z = dict(center=.135,upper=.14)
        row = dict(joint=z,pads=z,fusion=z)
        self.assertEqual(d.features(row),d.features(dict(row,mass=155)))
        self.assertIsNone(d.decide({},dict(row,pads=None))["learned"])

    def test_separation_and_boundary(self):
        x = [[m,2.,m,4.] for m in (135,136,154,155)]
        model = d.fit(x,[135,135,155,155])
        self.assertLess(d.score(model,x[0]),model["threshold"])
        self.assertGreaterEqual(d.score(model,x[-1]),model["threshold"])
        z = dict(center=.135,upper=.14)
        row = dict(joint=z,pads=z,fusion=z)
        model["threshold"] = d.score(model,d.features(row))
        self.assertFalse(d.decide(model,row)["learned"])

    def test_training(self):
        model = d.train()
        self.assertLessEqual(model["threshold"],-3.)
        self.assertEqual(len(model["weight"]),4)
