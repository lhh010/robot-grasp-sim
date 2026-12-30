import unittest

import numpy as np

from robot_grasp.so101 import ordered_tactile as o, tactile_timing as t


class OrderedTactileTests(unittest.TestCase):
    def test_schedule(self):
        for split,n in (("train",80),("dev",48),("holdout",240)):
            jobs=o.jobs(split)
            self.assertEqual(len(set(jobs)),n)
            self.assertEqual(len({x[4] for x in jobs}),len(o.SEEDS[split]))
        for a,b in (("train","dev"),("train","holdout"),("dev","holdout")):
            self.assertFalse(set(o.SEEDS[a]) & set(o.SEEDS[b]))
            self.assertFalse(set(o.OBJECTS[a]) & set(o.OBJECTS[b]))
        self.assertNotIn(o.SURFACES["holdout"][1], o.SURFACES["train"])

    def test_channel_no_label(self):
        args=o.jobs("holdout")[0]
        for x,y in zip(o.channel(args,9150),o.channel((*args[:5],155,1.20),9150)):
            np.testing.assert_array_equal(x,y)
        self.assertFalse(np.array_equal(o.channel(args,9150)[1],o.channel(args,9151)[1]))

    def test_causal_prefix_and_summary_parity(self):
        # The 4th packet at source 40 is usable only on step 61.
        raw=[[0,"lower",0,0,0,0],[10,"close",1,2,0,20],[20,"lift",1,2,0,21],
             [30,"lift",1,2,0,22],[40,"lift",3,4,0,25]]
        trace=[[x[0],x[1],x[2],x[3],x[5]] for x in raw]
        ch=([False]+[True]*4,np.zeros((5,2)),np.arange(5))
        self.assertIsNone(o.extract(trace,49,ch))
        f=o.extract(trace,50,ch)
        self.assertEqual(f[:6],t.extract(raw,50,ch))
        self.assertEqual(f,o.extract(trace[:4],50,ch))
        self.assertNotEqual(f,o.extract(trace,60,ch))

    def test_order_sensitive_not_summary(self):
        ch=([True]*4,np.zeros((4,2)),np.zeros(4))
        x=[[10*i+1,"lift",i+1,2*(i+1),20+i] for i in range(4)]
        y=[[row[0],row[1],*old[2:]] for row,old in zip(x,reversed(x))]
        a,b=(o.extract(z,60,ch) for z in (x,y))
        self.assertEqual(a[:9],b[:9])
        np.testing.assert_array_equal(a[9:],-np.asarray(b[9:]))

    def test_future_stop_not_gate(self):
        args=o.jobs("dev")[0]
        trace=[[i*10+1,"lift",1,2,3] for i in range(100)]
        r=dict(args=args,gate="admitted",close=100,lift=700,complete=1000,
               abort=None,early_open=None,stop_step=700,trace=trace)
        # Stop after the last classification time cannot affect it.
        a=o.observations(r,9150)
        b=o.observations(dict(r,stop_step=None),9150)
        self.assertEqual(a,b)
        self.assertIsNone(o.observations(dict(r,abort=299),9150)["400"])

    def test_conservative_calibration(self):
        def row(m,v):
            return dict(args=("dev","box",1,1,1,m,1.),
                        votes={str(t):{k:v for k in o.KINDS} for t in o.TIMES})
        pred=[row(155,0),row(135,0),row(155,None)]
        model=o.calibrate(pred)
        self.assertEqual(model["400"]["ordered"],-1)
        self.assertEqual(o.metrics(pred,400,"ordered",-1)["coverage"],0)
        self.assertEqual(o.metrics(pred,400,"ordered",7)["heavy_as_light"],1)

    def test_equal_features_neighbor_and_missing(self):
        model=dict(rows=[[1.]*12]*15,scale=[1.]*12,heavy=[True]*3+[False]*12)
        self.assertIsNone(o.votes(model,None,"ordered"))
        for kind in o.KINDS:
            self.assertEqual(o.votes(model,[1.]*12,kind),3)

    def test_compact_and_surface_parity(self):
        import json
        import lzma
        from pathlib import Path
        import tempfile
        rows=[dict(args=list(x),status="candidate",frame_hashes=["frame"],
                   candidate=None,gate="admitted",path_hash="path") for x in o.jobs("dev")]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for i in range(0,len(rows),4):
                (root/f"{i:03}.xz").write_bytes(lzma.compress(json.dumps(rows[i:i+4]).encode()))
            o.compact("dev",root)
            self.assertEqual(o.load("dev",root),rows)
            self.assertEqual(len(list(root.glob("*.xz"))),len(o.SEEDS["dev"]))
            p=root/"000.xz"
            changed=json.loads(lzma.decompress(p.read_bytes()))
            changed[1]["path_hash"]="different"
            p.write_bytes(lzma.compress(json.dumps(changed).encode()))
            with self.assertRaisesRegex(ValueError,"surface changed"):
                o.load("dev",root)
