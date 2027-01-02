import json
import lzma
import unittest
from unittest.mock import patch

from robot_grasp.so101 import reference_height as a


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(lzma.decompress(p.read_bytes()))
                    for p in sorted((a.ROOT/"dev").glob("*.xz"))]

    def test_archive(self):
        self.assertEqual(a.analyze(self.rows,"dev"),json.loads((a.ROOT/"dev/summary.json").read_bytes()))
        with self.assertRaisesRegex(ValueError,"gate failed"):
            a.guard(a.ROOT)

    def test_disjoint(self):
        self.assertTrue(set(a.SEEDS["dev"]).isdisjoint(a.SEEDS["holdout"]))
        self.assertTrue(set(a.ITEMS["dev"]).isdisjoint(a.ITEMS["holdout"]))
        with self.assertRaises(ValueError):
            a.analyze(self.rows[::-1],"dev")

    def test_invalid_record(self):
        for key in ("missing","marker","expired","mismatch"):
            self.assertFalse(a.decide(True,40,*a.record(self.rows[0],key))["admit"])
        with patch.object(a,"marker",return_value=40):
            self.assertFalse(a.decide(False,40,None,"valid")["admit"])
            self.assertFalse(a.decide(True,40.81,None,"valid")["admit"])
            self.assertTrue(a.decide(True,40.79,None,"valid")["admit"])

    def test_no_job_leak(self):
        x = self.rows[1]
        y = dict(x,job=self.rows[0]["job"])
        first,second = a.evaluate(x),a.evaluate(y)
        for key in a.STREAMS:
            self.assertEqual(first[key],second[key])
