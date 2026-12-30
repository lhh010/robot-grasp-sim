import unittest
from robot_grasp.so101 import paired_bounds as b


class PairedTests(unittest.TestCase):
    def outcome(self,success,peak=1,collision=False):
        return dict(success=success,peak=peak,collision=collision)

    def test_threshold(self):
        self.assertTrue(b.strict(self.outcome(True,10)))
        self.assertFalse(b.strict(self.outcome(True,10.01)))
        self.assertFalse(b.strict(self.outcome(True,1,True)))

    def test_existing_exposure(self):
        x=dict(args=[],stock=self.outcome(False,12),early=self.outcome(True,14))
        r=b.classify(x,"stock")
        self.assertTrue(r["missed"])
        self.assertEqual(r["strict"],"unsafe_success")
        x["stock"]["peak"]=2
        self.assertTrue(b.classify(x,"early")["chosen_risk"])

    def test_no_double_count(self):
        for version,r in b.audit().items():
            z=r["total"]
            self.assertEqual(sum(z["strict"].values()),z["n"])
            self.assertEqual(sum(z["rescue"].values()),z["n"])
            self.assertEqual(z["n"],{"42":198,"43":128,"45":96,"46":96}[version])
