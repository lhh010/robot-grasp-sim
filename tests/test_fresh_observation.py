import unittest
from dataclasses import replace
from robot_grasp.so101 import fresh_observation as r

class FreshObservationTests(unittest.TestCase):
    def frames(self,offset):
        return [r.Frame(s,offset+i+1,offset+i+1,"same-depth","same-world") for i,s in enumerate(r.SOURCES)]
    def test_new_identical_observations(self):
        self.assertTrue(r.valid_frames(self.frames(4),self.frames(0)))
    def test_mixed_stale_and_duplicate(self):
        first=self.frames(0);retry=self.frames(4);retry[3]=first[3]
        self.assertFalse(r.valid_frames(retry,first))
        retry=self.frames(4);retry[3]=replace(retry[3],seq=retry[2].seq)
        self.assertFalse(r.valid_frames(retry,first))
    def test_decision_refuses_stale_before_motion(self):
        first=self.frames(0);retry=self.frames(4);retry[3]=first[3]
        missing=(object(),None,[("box",None),("unknown_missing_depth",None)],("unknown_disagreement",None))
        ok=(missing[0],None,[("box",None),("box",None)],("box",None))
        seq=iter([(missing,first),(ok,retry)])
        result,decision=r.select(lambda:next(seq),True)
        self.assertEqual(decision,"refused retry");self.assertEqual(result[3][0],"unknown_freshness")
        moves=[];o=r.Observer(None,None,None,None,"retry")
        o.authorized=decision in ("first","retry")
        with self.assertRaises(RuntimeError):o.step(lambda:moves.append(True))
        self.assertFalse(moves)
        seq=iter([(missing,first),(ok,self.frames(4))])
        self.assertEqual(r.select(lambda:next(seq),True)[1],"retry")
    def test_valid_no_retry(self):
        calls=[];ok=(object(),None,[],("empty",None))
        def capture():calls.append(1);return ok,self.frames(0)
        self.assertEqual(r.select(capture,True)[1],"first");self.assertEqual(len(calls),1)
    def test_seed_cohort(self):
        self.assertFalse(set(r.SEEDS["dev"])&set(r.SEEDS["holdout"]))
        with self.assertRaises(ValueError):r.summary([],"dev")
