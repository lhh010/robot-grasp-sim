import unittest

from robot_grasp.so101 import preloss_shadow as p


class PrelossTests(unittest.TestCase):
    def test_delivered_lead_uses_boundaries_and_loss_onset(self):
        self.assertEqual([p.bucket(t,100,120) for t in (24,25,80,81,100,119,120,None)],
                         ["too_early","timely","timely","short_lead","after_loss_before_desk",
                          "after_loss_before_desk","other_late","silent"])
        row={"events":{"both_off":{"onset":{"t":.200},"confirmed":{"t":.218}},
                       "desk_after_air":{"t":.246},"damage":{"t":.180}}}
        self.assertEqual(p.label(row),(100,123,90))
        row["events"]["desk_after_air"]["t"]=.200
        self.assertEqual(p.label(row),(None,100,90))

    def test_packet_mask_exact_and_slip_validity(self):
        a,b,g,s,f=p.PACK.unpack(p.pack([.0101,.0099],.0481,None,"carry"))
        self.assertEqual((a,b,g,s,f),(1,1,962,255,5))
        self.assertEqual(p.PACK.unpack(p.pack([0.,0.],.02,0.,"place"))[3],0)

    def test_delay_and_phase_and_missing_packet_at_end(self):
        sequence=[(40,40,1000,255,3) if t < 25 else (30,0,1000,255,1)
                  for t in range(0,61,5)]
        self.assertEqual(p.first_alerts(0,60,sequence,0,10)["one_side"],50)
        self.assertEqual(p.first_alerts(0,60,sequence,5,10)["one_side"],45)
        self.assertIsNone(p.first_alerts(0,50,sequence,5,20)["one_side"])

    def test_invalid_slip_breaks_two_sample_streak(self):
        seq=[(30,30,1000,s,3) for s in (0,0,30,0,255,0,30,0,30)]
        self.assertIsNone(p.first_alerts(0,35,seq,0,0)["slip"])
        self.assertEqual(p.first_alerts(0,40,seq,0,0)["slip"],40)

    def test_capture_reset_keeps_the_stock_fixture(self):
        a=p.Rule("so101","mug")
        ref=p.w.WindowTrial("so101","mug")
        a.pressure=False
        a.reset(5681000,True)
        ref.reset(5681000,True)
        self.assertEqual(a.pick_pose()[0].tolist(),ref.pick_pose()[0].tolist())
        self.assertEqual(a.pick_pose()[1],ref.pick_pose()[1])
        self.assertIsNone(a.capture_start)

    def test_alerts_before_cutoff_do_not_use_future(self):
        seq=[(30,30,1000,2,3)]*6+[(15,2,980,30,5)]*7
        for d in (0,10,20):
            full=p.first_alerts(0,60,seq,0,d)
            pre=p.first_alerts(0,40,seq[:9],0,d)
            self.assertEqual(pre,{k:v if v is not None and v<=40 else None for k,v in full.items()})
        self.assertEqual(p.first_alerts(0,60,seq,0,0)["force"],30)


if __name__ == "__main__":
    unittest.main()
