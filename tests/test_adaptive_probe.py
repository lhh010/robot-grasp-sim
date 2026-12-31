import unittest

from robot_grasp.so101 import adaptive_probe as a


class TestAdaptiveProbe(unittest.TestCase):
    def test_all_switches_and_one_error(self):
        for k in range(1,81):
            for bad in range(19):
                calls = []
                def read(i):
                    invert = len(calls)==bad
                    calls.append(i)
                    return float(i),100*((i<k)!=invert)
                self.assertEqual(a.search(read,True),k-1.5)
                self.assertLessEqual(len(calls),19)

    def test_refuse_bad_endpoints(self):
        for value in (0.,50.,100.,float("nan")):
            self.assertIsNone(a.search(lambda i:(i,value),True))
        for spacing in (0,-1,4):
            self.assertIsNone(a.search(lambda i:(i*spacing,100*(i<42)),True))

    def test_no_majority(self):
        y = iter([0,50,100,0,0])
        self.assertIsNone(a.search(lambda i:(i,next(y)),True))

    def test_fault_record(self):
        p = [dict(center=i,loads=[100*(i<k) for k in (28,44,72)]) for i in range(81)]
        for block in a.calibrations(p,9):
            self.assertEqual(block["vote"]["edge"],block["vote_fault"]["edge"])
            self.assertNotEqual(block["single"]["edge"],block["single_fault"]["edge"])
            self.assertEqual(len(block["coarse"]["reads"]),21)
            self.assertEqual(sum(i==40 for i,x,y in block["vote_fault"]["reads"]),3)

    def test_new_pairs(self):
        self.assertEqual(len(set(a.jobs("holdout"))),240)
        self.assertEqual(len(set(a.jobs("dev"))),48)
        self.assertFalse(set(a.SEEDS["holdout"]) & set(a.e.SEEDS["holdout"]))
