import unittest

from robot_grasp.so101 import novel_exit as ex
from robot_grasp.so101.novel_transport import TransportDetector, CONDITIONS, timing, check_packets

def vector(detector,last=40,skip=(),release=False):
    alarm=None
    for t in range(150):
        if t<=last and t%10==0 and t not in skip:
            detector.sample(t,"place",(.2,.2) if t<30 else (0.,0.))
        found=detector.deliver(t,"release" if release and t>=61 else "place")
        if found is not None:
            alarm=found
    return alarm

class TransportTests(unittest.TestCase):
    def test_packet_manifest(self):
        packets=[[0,1,11,"lift",0.,0.,"delivered","lift"],
                 [10,11,21,"lift",0.,0.,"pending",None],
                 [20,21,31,"lift",0.,0.,"pending",None]]
        check_packets(packets,21,0,10,())
        for bad in ([],packets[:2],packets[::-1],packets[:1]*3):
            with self.assertRaises(ValueError):
                check_packets(bad,21,0,10,())
        packets[1][6]="delivered"
        with self.assertRaises(ValueError):
            check_packets(packets,21,0,10,())

    def test_nominal_legacy_parity(self):
        old=vector(ex.Detector())
        new=vector(TransportDetector())
        self.assertEqual(old,new)
        self.assertEqual(new["command_step"],61)

    def test_gap_not_zero_or_contiguous(self):
        self.assertEqual(vector(ex.Detector(),50,(40,))["command_step"],71)
        self.assertIsNone(vector(TransportDetector(),50,(40,)))
        self.assertEqual(vector(TransportDetector(),60,(40,))["command_step"],81)
        self.assertIsNone(vector(TransportDetector(drop=(4,5)),50))

    def test_release_gate(self):
        self.assertIsNone(vector(TransportDetector(),release=True))

    def test_stress_transport_ticks(self):
        d=TransportDetector(*CONDITIONS["stress"])
        for t in range(160):
            d.sample(t,"place",(.2,.2) if t<35 else (0.,0.))
            d.deliver(t,"place")
        self.assertEqual([p[0] for p in d.packets if p[6]=="dropped"],[45,55])
        self.assertEqual(d.alarm["command_step"],116)
        self.assertEqual(d.alarm["sample_step"],75)
        self.assertEqual(d.gaps,1)

    def test_timing_boundaries(self):
        b=dict(exit=dict(trigger=dict(command_step=20)),
               trace=dict(events={k:dict(row=[s]) for k,s in
                           (("loss_start",10),("support_after_loss_confirmation",20),("first_mutual",30))}))
        self.assertEqual(timing(b)["classification"],"after_desk_before_mutual")
        b["exit"]["trigger"]["command_step"]=30
        self.assertEqual(timing(b)["classification"],"at_or_after_mutual")
        b["exit"]["trigger"]["command_step"]=19
        self.assertEqual(timing(b)["classification"],"before_desk")

if __name__=="__main__":
    unittest.main()
