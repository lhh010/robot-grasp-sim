import unittest
from robot_grasp.so101 import retention_chronology as r

class RetentionChronologyTests(unittest.TestCase):
    def test_masks_and_threshold(self):
        self.assertEqual(r.low_flags([0.015,.4]),dict(either=True,both=False,left_only=True,right_only=False))
        self.assertEqual(r.low_flags([.4,.015]),dict(either=True,both=False,left_only=False,right_only=True))
        self.assertTrue(r.low_flags([0,0])["both"])
        self.assertFalse(r.low_flags([.2,.2])["either"])

    def test_onset_and_confirmation_differ(self):
        s=r.Streak()
        for tick in range(100,110):
            s.update(True,{"tick":tick},{"tick":99},[])
        result=s.finish()
        self.assertEqual(result["confirmed"]["onset"]["tick"],100)
        self.assertEqual(result["confirmed"]["confirmation"]["tick"],109)
        self.assertEqual(result["confirmed"]["last_bilateral"]["tick"],99)

    def test_transient_and_censoring(self):
        s=r.Streak()
        for tick in range(9):
            s.update(True,{"tick":tick},None,[])
        self.assertIsNone(s.confirmed)
        s.update(False,{"tick":9},None,[])
        s.update(True,{"tick":10},None,[])
        result=s.finish()
        self.assertEqual(result["censored"]["count"],1)
        self.assertEqual(result["first_excursion"]["tick"],0)
        self.assertIsNone(result["confirmed"])

    def test_missing_cohort_rejected(self):
        with self.assertRaises(ValueError):
            r.summarize([],"holdout")
        self.assertFalse(set(r.SEEDS["dev"])&set(r.SEEDS["holdout"]))

if __name__=="__main__": unittest.main()
