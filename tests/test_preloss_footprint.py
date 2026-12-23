import unittest
from unittest.mock import patch
from robot_grasp.so101 import preloss_footprint as p

class PrelossFootprintTests(unittest.TestCase):
    def test_missing_and_quantization(self):
        self.assertEqual(p.quant(None,.001),p.MISSING)
        self.assertEqual(p.quant(.002,.001),2)
        self.assertEqual(p.quant(-1e6,.001),-32767)
        self.assertEqual(p.TRUTH.size,28)

    def test_loss_requires_confirm_before_desk_and_uses_onset(self):
        lane={"chronology":{"armed":True,"either":{"onset":100,"confirmation":109},
                             "both":{"onset":120,"confirmation":129},"first_desk":140}}
        self.assertEqual(p.loss_tick(lane),100)
        self.assertEqual(p.loss_tick(lane,"both"),120)
        lane["chronology"]["first_desk"]=128
        self.assertIsNone(p.loss_tick(lane))

    def test_other_only_same_offset_and_prechecked(self):
        rows={"original":{"offset_mm":0,"yaw_deg":0},
              "different_offset":{"offset_mm":3,"yaw_deg":5},
              "alternate":{"offset_mm":0,"yaw_deg":5}}
        with patch.object(p.yaw,"choose",side_effect=lambda pool,extra:list(pool.items())),patch.object(p.yaw,"Check") as ck:
            ck.return_value.later.return_value={"carry":[2.]}
            key,reason=p.pick_other(object(),rows,{"alternate":"path"},"original")
            self.assertEqual(key,"alternate")
            self.assertIsNone(reason)
            ck.return_value.later.return_value={"carry":[.5]}
            self.assertIsNone(p.pick_other(object(),rows,{"alternate":"path"},"original")[0])

    def test_reject_incomplete(self):
        with self.assertRaises(ValueError):p.summary([],"holdout")
        self.assertFalse(set(p.SEEDS["holdout"])&set(p.SEEDS["dev"]))

    def test_sensor_packet_null_not_zero(self):
        b=p.shadow.pack([.2,.2],.04,None,"carry")
        self.assertEqual(p.shadow.PACK.unpack(b)[3],p.shadow.INVALID)

if __name__=="__main__":unittest.main()
