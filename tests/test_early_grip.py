import unittest
from robot_grasp.so101 import early_grip as a


class EarlyGripTests(unittest.TestCase):
    def test_assignments(self):
        dev,hold=a.jobs("dev"),a.jobs("holdout")
        self.assertEqual((len(dev),len(hold)),(36,48))
        self.assertFalse({x[0][4] for x in dev} & {x[0][4] for x in hold})
        self.assertEqual(len({x[0] for x in hold}),48)

    def test_unpaired_path(self):
        row=dict(args=[],decision=dict(candidate={},status="candidate"),
                 results={m:dict(status="admitted",path_hash=m) for m in a.MODES})
        with self.assertRaisesRegex(ValueError,"different paths"):
            a.pair(row,((),None))

    def test_unpaired_closure(self):
        row=dict(args=[],decision=dict(candidate={},status="candidate"),
                 results={m:dict(status="admitted",path_hash="same",
                                 values={a.KEY:[dict(before=m)]}) for m in a.MODES})
        with self.assertRaisesRegex(ValueError,"unpaired closure"):
            a.pair(row,((),None))

    def test_no_candidate_does_not_count_as_pair(self):
        job=a.jobs("holdout")[0]
        case=a.pair(dict(args=job[0],decision=dict(candidate=None,status="original"),results={}),job)
        self.assertEqual(a.report([case])["paired"],0)
        self.assertIsNone(a.report([case])["early"]["peak_max"])
