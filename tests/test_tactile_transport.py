import unittest
import numpy as np
from robot_grasp.so101 import tactile_transport as t


class TransportTests(unittest.TestCase):
    def test_joint_vs_stagger_counts_and_partial_block(self):
        ticks=list(range(0,260,10))
        p,q=t.drops(ticks,"periodic")
        l,r=t.drops(ticks,"burst")
        a,b=t.drops(ticks,"stagger")
        self.assertEqual((sum(p),sum(q)),(sum(l),sum(r)))
        self.assertEqual((sum(a),sum(b)),(sum(l),sum(r)))
        self.assertEqual(sum(l[:20]),4)
        self.assertEqual(sum(not(x or y) for x,y in zip(l[:20],r[:20])),16)
        self.assertEqual(sum(not(x or y) for x,y in zip(a[:20],b[:20])),12)
        self.assertEqual(sum(p[20:]),sum(l[20:]))
        for n in range(1,50):
            for start in (0,10,20,30,40):
                ticks=list(range(start,start+10*n,10))
                p,_=t.drops(ticks,"periodic")
                l,r=t.drops(ticks,"burst")
                a,b=t.drops(ticks,"stagger")
                self.assertEqual(sum(p),sum(l));self.assertEqual(sum(l),sum(r))
                self.assertEqual(sum(l),sum(a));self.assertEqual(sum(a),sum(b))

    def test_union_and_no_cached_evidence(self):
        h=t.old.packet((.03,.03),.034,"carry")
        l=t.old.packet((0.,0.),.034,"carry")
        stream=[h]*40+[l]*100
        ticks=list(range(0,140,10))
        left=[False]*4+[True,False]*5;right=[False]*4+[False,True]*5
        x=t.detector(0,stream,ticks,10,left,right)
        union=[a or b for a,b in zip(left,right)]
        y=t.detector(0,stream,ticks,10,union,union)
        self.assertEqual(x,y)
        self.assertIsNone(x["load"]);self.assertIsNotNone(x["armed"])
        with self.assertRaises(ValueError):t.detector(0,stream,[0,0],0,[False]*2,[False]*2)

    def test_equal_count_can_have_different_alarm(self):
        h=t.old.packet((.03,.03),.034,"carry")
        l=t.old.packet((0.,0.),.034,"carry")
        stream=[h]*240+[l]*30+[h]*100
        p=t.replay(0,stream,0,10,"periodic");b=t.replay(0,stream,0,10,"burst")
        self.assertEqual(p["counts"]["pairs"],b["counts"]["pairs"])
        self.assertNotEqual(p["load"],b["load"])

    def test_arrival_before_end_and_legacy_parity(self):
        h=t.old.packet((.03,.03),.034,"lift");l=t.old.packet((0.,0.),.034,"carry")
        stream=[h]*20+[l]*50
        x=t.replay(0,stream,0,10,"none")
        self.assertEqual(x["load"],40);self.assertEqual(x["load_acquired"],30)
        self.assertEqual(x["counts"]["late"],1)
        self.assertIsNone(t.replay(None,[],0,10,"burst")["load"])

    def test_observer_preserves_exact_stock(self):
        a=t.Continuous("so101","mug");b=t.old.Continuous("so101","mug")
        for e in (a,b):
            e.reset(5861000,True);e.evaluate(np.zeros(4))
        observed=a.record();observed.pop("jaw_hits")
        self.assertEqual(observed,b.record())

    def test_leads_strict_and_no_missing_targets(self):
        e={"loss":10,"desk":30}
        self.assertEqual(t.lead(e,"desk",20),20)
        self.assertIsNone(t.lead(e,"desk",30));self.assertIsNone(t.lead(e,"desk",9))
        with self.assertRaises(ValueError):t.analyze([],"dev")


if __name__=="__main__":unittest.main()
