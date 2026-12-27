import json
from pathlib import Path
import unittest
import numpy as np
from robot_grasp.so101 import loss_sensor as l


class LossSensorTests(unittest.TestCase):
    def test_unknown_is_not_zero(self):
        for mode in ("raw","median"):
            d=l.Detector(mode)
            for i in range(1,576): d.update(i,None)
            self.assertIsNone(d.first)
            self.assertFalse(d.boundary)

    def test_missing_does_not_count(self):
        d=l.Detector("median")
        for i in range(1,95): d.update(i,[i,[0.,0.]])
        for i in range(95,100): d.update(i,None)
        self.assertIsNone(d.first)
        self.assertEqual(d.streak,0)

    def test_delay_is_causal(self):
        args=("box",36,33,6221000,90)
        ch=l.realization(args,"delay")
        forces=[[1.,1.]]*100+[[0.,0.]]*100
        self.assertIsNone(l.receive(forces,20,ch))
        self.assertEqual(l.receive(forces,21,ch),[1,[1.,1.]])
        self.assertEqual(l.receive(forces,121,ch),[101,[0.,0.]])
        with self.assertRaises(ValueError): l.receive(forces[:90],121,ch)

    def test_clean_original_condition(self):
        args=("box",36,33,6221000,90)
        forces=[[1.,1.]]*100+[[0.,0.]]*475
        n,b,_=l.replay(forces,args,"clean","raw")
        self.assertEqual(n,l.early.trigger(forces))
        self.assertTrue(b)

    def test_split(self):
        self.assertFalse(set(l.SIZES["dev"]) & set(l.SIZES["holdout"]))
        self.assertFalse(set(l.SEEDS["dev"]) & set(l.SEEDS["holdout"]))
        self.assertEqual(len(l.jobs("holdout")),480)

    def test_alpha11_physical_parity(self):
        physical=("box",36,33,6221000,90)
        ref=l.early.worker(physical)["runs"]
        row=l.simulate(("dev",*physical,"clean"))
        l.verify(row)
        for a,b in zip(ref,row["runs"][:2]):
            self.assertEqual(a["trajectory"],b["trajectory"])
            self.assertEqual(a["first"],b["first"])

    def test_archives(self):
        root=Path("experiments/loss_sensor")
        for split in l.SIZES:
            if not (root/split/"summary.json").exists():
                self.skipTest("collection pending")
            self.assertEqual(l.summarize(root/split,split),json.loads((root/split/"summary.json").read_text()))
