import json
from pathlib import Path
import unittest
import numpy as np
from robot_grasp.so101 import carry_chronology as c


def sample(step,phase,force=(.5,.5),gap=35.):
    return [step,phase,*force,0.,gap,0.,0.,0.,0.,0.,False]


class CarryChronologyTests(unittest.TestCase):
    def test_force_rounding_only(self):
        x = .7550856334009923
        y = np.nextafter(x,np.inf)
        packet = [[420,[.82,x]]]
        self.assertTrue(c.packets_match(packet,[[420,[.82,y]]]))
        for other in ([],[None],[[421,[.82,x]]],[[420,[.82,np.nextafter(y,np.inf)]]]):
            self.assertFalse(c.packets_match(packet,other))

    def test_split(self):
        self.assertFalse(set(c.SIZES["dev"]) & set(c.SIZES["holdout"]))
        self.assertFalse(set(c.SEEDS["dev"]) & set(c.SEEDS["holdout"]))
        self.assertEqual(len(c.jobs("holdout")),720)

    def test_no_alarm_in_release(self):
        args=("dev","box",34,35,6231000,90)
        t=[sample(j,"lift") for j in range(1,60,10)]
        t.extend(sample(j,"release",(0.,0.),10.) for j in range(61,130,10))
        self.assertTrue(all(x is None for x in c.alarm(t,{"lift":60},args,"clean")["first"].values()))

    def test_shrink_and_bilateral_causality(self):
        args=("dev","box",34,35,6231000,90)
        t=[sample(j,"lift") for j in range(1,60,10)]
        t.extend(sample(j,"carry",(0.,0.),30.) for j in range(61,100,10))
        r=c.alarm(t,{"lift":60},args,"clean")
        self.assertEqual(r["reference_gap_mm"],35.)
        self.assertEqual(r["first"]["gap"]["step"],71)
        self.assertEqual(r["first"]["bilateral"]["step"],81)
        self.assertEqual(r["first"]["any"]["step"],71)
        self.assertIsNone(r["first"]["unilateral"])
        mixed=c.alarm(t,{"lift":60},args,"mixed")
        for x in mixed["first"].values():
            if x: self.assertEqual(x["step"]-x["source_step"],20)

    def test_deterministic_channel(self):
        a=("holdout","cylinder",32,30,6230100,145)
        x=c.shadow_channel(a,500,"mixed")
        y=c.shadow_channel(a,500,"mixed")
        for i in range(3): np.testing.assert_array_equal(x[i],y[i])
        self.assertEqual(x[3],2)
        self.assertFalse(x[0].all())

    def test_archives(self):
        root=Path("experiments/carry_chronology")
        for split in c.SIZES:
            if not (root/split/"summary.json").exists():
                self.skipTest("collection pending")
            self.assertEqual(c.summarize(root/split,split),json.loads((root/split/"summary.json").read_text()))
