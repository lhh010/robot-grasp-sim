"""Check the package entry points and bundled assets without opening a viewer."""
import importlib
import pkgutil
import unittest

import robot_grasp
from robot_grasp.core import grasp, lab, train_ppo
from robot_grasp.paths import DATA_DIR, IMAGES, REPORTS, WEIGHTS_DIR
from robot_grasp.vision import rgbd


class LayoutTests(unittest.TestCase):
    def test_package_imports(self):
        for info in pkgutil.walk_packages(robot_grasp.__path__, "robot_grasp."):
            with self.subTest(module=info.name):
                importlib.import_module(info.name)

    def test_bundled_paths(self):
        self.assertTrue(grasp.SCENE.is_file())
        for asset in (lab.MODEL, train_ppo.WEIGHTS, rgbd.MODEL):
            self.assertEqual(asset.parent, WEIGHTS_DIR)
            self.assertTrue(asset.is_file(), asset)
        for asset in (DATA_DIR / "elastic_results.json", IMAGES / "lab-preview.png",
                      REPORTS / "comparison.html"):
            self.assertTrue(asset.is_file(), asset)
