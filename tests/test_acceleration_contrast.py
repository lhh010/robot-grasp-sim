import unittest
import json
import lzma

import numpy as np

from robot_grasp.so101 import acceleration_contrast as a


class AccelerationContrastTests(unittest.TestCase):
    def test_centered_force_uses_later_packet(self):
        jac=np.array([.3,0,0,0,0])
        ref={i:(10*i+1,"lower",np.zeros(5),jac,0.,np.zeros(2)) for i in range(16)}
        ref.update({20:(201,"lift",.8*jac,jac,-1.,np.array([.4,.4])),
                    21:(211,"lift",1.*jac,jac,1.,np.array([.5,.5]))})
        arrivals={i:10*i+22 for i in range(16)}
        arrivals.update({20:222,21:242})
        plan=dict(close=171,lower=151)
        early=a.pairs(ref,arrivals,plan,230,240)
        self.assertEqual(len(early["eligible"]),0)
        later=a.pairs(ref,arrivals,plan,250,240)
        p=later["eligible"][0]
        self.assertEqual((p["step"],p["acc_step"],p["available"]),(201,211,242))
        self.assertAlmostEqual(p["joint"],.8)
        self.assertEqual(p["a"],1.)
        original=a.pairs(ref,arrivals,plan,250,240,False)["eligible"][0]
        self.assertEqual(original["a"],-1.)

    def test_free_intercept_removes_force_offset(self):
        x=np.array([-1.,2.,-.5,.4,0.])
        t=np.arange(len(x),dtype=float)
        s=np.ones(len(x))*.1
        for trend in (False,True):
            y=.135*x+1.35
            if trend:
                y=y+.03*t
            fit=a.fit(x,t,y,s,trend)
            self.assertAlmostEqual(fit["slope_g"],135.)
            self.assertAlmostEqual(a.fit(x,t,y-.06,s,trend)["slope_g"],135.)
            self.assertAlmostEqual(a.fit(x,t,y-.006*(9.81+x),s,trend)["slope_g"],129.)

    def test_drift_confounds_monotonic_acceleration(self):
        t=np.arange(8,dtype=float)/10
        std=np.full(8,.12)
        x=2*t-.5
        y=.15*x+1
        self.assertIsNotNone(a.fit(x,t,y,std,False)["sd_g"])
        self.assertIsNone(a.fit(x,t,y,std,True)["sd_g"])
        self.assertIsNone(a.fit(np.ones(8),t,y,std,False)["sd_g"])

    def test_weighted_information(self):
        x=np.array([-2.,2.,-2.,2.])
        t=np.arange(4,dtype=float)
        s=np.full(4,.12)
        fit=a.fit(x,t,x,s,False)
        self.assertAlmostEqual(fit["sd_g"],30.)
        self.assertLess(a.fit(x,t,x,s,True)["info"],fit["info"])

    def test_qualifying_requires_precision_and_samples(self):
        for n,sd,ok in ((4,1.,False),(5,None,False),(5,11.,False),(5,10.,True)):
            self.assertEqual(a.eligible(dict(aligned=dict(n=n,fit={"trend":{"joint_pads_sd_g":sd}}))),ok)
        self.assertFalse(a.eligible(dict(reason="cutoff")))

    def test_new_preflight_cohort(self):
        self.assertEqual(len(a.jobs()),12)
        self.assertEqual(len(set(a.jobs())),12)
        self.assertEqual({r[-2] for r in a.jobs()},{135,155})

    def test_replay_limits(self):
        a.check_replay({"fit":{"slope_g":1.+1e-10}}, {"fit":{"slope_g":1.}})
        for key, value, old in (("slope_g",1.001,1.), ("a",1.+1e-13,1.),
                                ("info",float("nan"),0.), ("passed",1,True)):
            with self.assertRaises(ValueError):
                a.check_replay({"fit":{key:value}}, {"fit":{key:old}})

    def test_archived_preflight(self):
        out=a.ROOT/"preflight"
        if not (out/"cases.json.xz").exists():
            self.skipTest("archive not collected")
        rows=[x for p in sorted(out.glob("[0-9][0-9].xz"))
              for x in json.loads(lzma.decompress(p.read_bytes()))]
        result=a.analyze(rows)
        a.check_replay(result,json.loads(lzma.decompress((out/"cases.json.xz").read_bytes())))
        a.check_replay({k:v for k,v in result.items() if k!="cases"},
                         json.loads((out/"summary.json").read_bytes()))
        self.assertEqual(result["physics"]["strict"],12)
        self.assertFalse(result["passed"])
        for c in result["cases"]:
            for stream in a.STREAMS:
                for ms in a.TIMES:
                    z=c[stream][str(ms)]["aligned"]
                    for packet in z["eligible"]:
                        self.assertEqual(packet["acc_step"],packet["step"]+10)
                        self.assertEqual(packet["available"],max(packet["arrival"],packet["acc_arrival"]))
                    for fit in z["fit"].values():
                        for channel in ("joint","pads"):
                            if fit[channel]["slope_g"] is not None:
                                self.assertAlmostEqual(fit[channel]["additive_delta_g"],0.,places=6)
                                self.assertAlmostEqual(fit[channel]["mass_equivalent_delta_g"],-6.,places=6)


if __name__=="__main__":
    unittest.main()
