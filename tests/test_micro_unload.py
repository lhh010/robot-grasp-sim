import json,lzma
from pathlib import Path
import unittest
from robot_grasp.so101 import micro_unload as a

class MicroUnloadTests(unittest.TestCase):
    def test_history_and_source_gate(self):
        hist=[(n,.03+n*1e-6,2.) for n in range(51)]
        self.assertTrue(a.opening_gate(hist))
        self.assertFalse(a.opening_gate(hist[1:]))
        self.assertFalse(a.opening_gate(hist[:-1]+[(50,.031,2.)]))
        self.assertFalse(a.opening_gate(hist[:-1]+[(50,.03005,1.9)]))
        p=[dict(source=1,force=[.15,0]),dict(source=11,force=[0,.2])]
        self.assertTrue(a.packet_gate(p))
        self.assertFalse(a.packet_gate([p[0],p[0]]))
        self.assertFalse(a.packet_gate([p[0],dict(source=11,force=[.14,0])]))

    def test_no_unsafe_dev_choice(self):
        good=dict(supported_relief=1,release_gain=1,safe_gain=0)
        s=dict(counts=dict(up1=good,up2=dict(good,safe_gain=1,new_collision=1)))
        self.assertEqual(a.selection(s),"up1")
        s["counts"]["up1"]=dict(good,unsupported_or_moved=1)
        self.assertIsNone(a.selection(s))

    def test_archive(self):
        root=Path("experiments/micro_unload")
        if not (root/"dev/selection.json").exists() or not (root/"historical/summary.json").exists():self.skipTest("archive pending")
        sel=json.loads((root/"dev/selection.json").read_bytes())["selected"]
        for split in ("dev","historical","holdout"):
            if split=="holdout" and sel is None:continue
            if split=="holdout" and not (root/split/"summary.json").exists():self.skipTest("holdout pending")
            modes=a.MODES if split!="holdout" else ("base",sel)
            if split=="historical":
                rows=json.loads(lzma.decompress((root/split/"replay.json.xz").read_bytes()))
                for r in rows:a.verify(r,modes)
            else:rows=a.load(root/split,split,modes)
            s,cases=a.describe(rows,modes)
            self.assertEqual(a.c.canonical(s),a.c.canonical(json.loads((root/split/"summary.json").read_bytes())))
            self.assertEqual(a.c.canonical(cases),a.c.canonical(json.loads((root/split/"cases.json").read_bytes())))
            if split=="dev":self.assertEqual(a.selection(s),sel)
if __name__=="__main__":unittest.main()
