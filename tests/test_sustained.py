import json
from pathlib import Path
import unittest

from robot_grasp.so101 import sustained as s


class SustainedTests(unittest.TestCase):
    def test_delay_and_reset(self):
        trace = [[i,"place",2.1,0.] for i in (1,11,21)]
        noise = [[0.,0.]]*3
        self.assertIsNone(s.detect(trace,[True]*3,noise,40,3))
        self.assertEqual(s.detect(trace,[True]*3,noise,41,3),42)
        self.assertIsNone(s.detect(trace,[True,False,True],noise,80,3))
        trace[0][1] = "carry"
        self.assertIsNone(s.detect(trace,[True]*3,noise,100,3))
        self.assertEqual(s.detect(trace,[True]*3,noise,100,2),42)

    def test_cohorts(self):
        self.assertTrue(set(s.SEEDS["dev"]).isdisjoint(s.SEEDS["holdout"]))
        jobs = s.jobs("holdout")
        self.assertEqual(len(set(jobs)),120)
        self.assertEqual(sum(x[-1]==145 for x in jobs),60)

    def test_archives(self):
        for k in s.SEEDS:
            p = Path("experiments/sustained")/k
            self.assertEqual(s.summarize(p,k),json.loads((p/"summary.json").read_bytes()))
