import json
import unittest

from robot_grasp.so101 import order_ablation as a


class AblationTests(unittest.TestCase):
    def test_filter_independent_of_rank(self):
        good = dict(top=.040,margin=.005)
        better = dict(top=.040,margin=.010)
        self.assertEqual(a.choose([good,better],"filter"),0)
        self.assertEqual(a.choose([good,better],"rank"),1)
        for risk in (dict(good,top=.050),dict(good,margin=-.010)):
            self.assertEqual(a.choose([risk,good],"fixed"),0)
            self.assertEqual(a.choose([risk,good],"filter"),1)

    def test_views_are_lazy(self):
        good = [dict(top=.040,margin=.005),None]
        for key in ("front","top","retry"):
            frames = {"top" if key=="top" else "front":good}
            self.assertEqual(a.decide(frames.__getitem__,key,"rank")["index"],0)
        frames = {"front":[None,None],"top":good}
        self.assertEqual(len(a.decide(frames.__getitem__,"retry","filter")["attempts"]),2)

    def test_archive(self):
        data = a.analyze("dev")
        self.assertEqual(data,json.loads((a.ROOT/"dev.json").read_bytes()))
        for v in data["total"]["counts"].values():
            self.assertEqual(v["correct"]+v["wrong"]+v["reject"],56)
            self.assertEqual(v["reject"],v["empty_reject"]+v["missed"])

    def test_denominator(self):
        record = {v+"_"+r:dict(outcome="reject",frames=1,index=None)
                  for v in a.VIEWS for r in a.RULES}
        record["available"] = True
        record["retry_rank"] = dict(outcome="correct",frames=2,index=0)
        result = a.summarize([record])
        self.assertEqual(result["pairs"]["retry_rank_to_top_rank"]["regress"],1)
        self.assertEqual(result["counts"]["top_rank"]["missed"],1)
