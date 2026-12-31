import json
import lzma
import unittest

import numpy as np

from robot_grasp.so101 import observation_budget as o


class ObservationBudgetTests(unittest.TestCase):
    def test_vertex_bound_two_packets(self):
        t=[0.,.02]
        norm=[.3,.3]
        result=o.max_information(t,norm,False)
        expected=8*((.3/o.a.JOINT_SIGMA)**2+1/o.a.PAD_SIGMA**2)
        self.assertAlmostEqual(result["info"],expected)
        self.assertAlmostEqual(result["loose_info"],expected)
        self.assertIsNone(o.max_information(t,norm,True)["sd_g"])

    def test_convex_relaxation_bounds_interior(self):
        t=np.arange(8)*.02
        norms=np.linspace(.2,.4,8)
        rng=np.random.default_rng(704)
        for trend in (False,True):
            mat=o.design_matrix(t,(norms/o.a.JOINT_SIGMA)**2,trend)+o.design_matrix(
                t,np.full(len(t),1/o.a.PAD_SIGMA**2),trend)
            bound=o.max_information(t,norms,trend)
            interior=rng.uniform(-2,2,(1000,len(t)))
            info=np.einsum("bi,ij,bj->b",interior,mat,interior)
            self.assertLessEqual(float(max(info)),bound["info"]+1e-8)
            self.assertLessEqual(bound["info"],bound["loose_info"]+1e-8)

    def test_more_nuisance_cannot_add_information(self):
        t=np.arange(7)*.02
        n=np.full(7,.3)
        self.assertLessEqual(o.max_information(t,n,True)["info"],
                             o.max_information(t,n,False)["info"]+1e-8)
        self.assertIsNone(o.max_information([],[],True)["sd_g"])

    def test_oracle_force_and_noisy_acceleration(self):
        a=np.array([-1.,.8,-.3,.5,1.2])
        t=np.arange(len(a))*.02
        n=np.full(len(a),.3)
        y=.155*(9.81+a)
        m,s=o.fused_slope(a,t,n,y,y)
        self.assertAlmostEqual(m,155.)
        self.assertIsNotNone(s)
        shifted,_=o.fused_slope(a+0.5,t,n,y,y)
        self.assertAlmostEqual(shifted,155.)
        scaled,_=o.fused_slope(2*a,t,n,y,y)
        self.assertAlmostEqual(scaled,77.5)

    def test_instant_arrival_no_future(self):
        samples={i:(10*i+1,"lift") for i in range(5)}
        arr=o.arrivals_for({},samples,[False]*5,"instant",25)
        self.assertEqual(arr,{0:1,1:11,2:21})

    def test_archive_and_counterfactual(self):
        data=o.analyze()
        self.assertEqual(data["physical_reruns"],0)
        self.assertEqual(data["archived_trajectories"],36)
        for group in data["groups"].values():
            self.assertEqual(group["strict"],12)
            self.assertEqual(group["bounds"]["full"]["n"],[7.,7.,7.])
            self.assertEqual(group["bounds"]["instant"]["n"],[9.,9.,9.])
            for delay in ("full","instant"):
                self.assertEqual(group["bounds"][delay]["intercept"]["possible"],0)
                self.assertEqual(group["bounds"][delay]["trend"]["possible"],0)
            self.assertEqual(group["transport"]["full_stress"]["qualifying"],0)
            self.assertEqual(group["replay"]["oracle"]["155"]["valid"],384)
            self.assertEqual(group["replay"]["oracle"]["155"]["below145"],384)
        for rows in data["cases"].values():
            for case in rows:
                for mode,z in case["obs"].items():
                    self.assertEqual(z["n"],len(z["ids"]))
                    for step,astep,arr,aa in z["ids"]:
                        self.assertEqual(astep,step+10)
                        self.assertLessEqual(max(arr,aa),z["deadline"]+1)
                        self.assertGreaterEqual(z["remaining_ms"],0)
                        if mode.startswith("instant"):
                            self.assertEqual((arr,aa),(step,astep))
                        else:
                            self.assertGreaterEqual(arr,step+21)
                            self.assertGreaterEqual(aa,astep+21)
        if (o.ROOT/"cases.json.xz").exists():
            o.check_replay(data,json.loads(lzma.decompress((o.ROOT/"cases.json.xz").read_bytes())))
            o.check_replay({k:v for k,v in data.items() if k!="cases"},
                           json.loads((o.ROOT/"summary.json").read_bytes()))

    def test_replay_counts_strict(self):
        o.check_replay({"x":1.0},{"x":1.+1e-8})
        with self.assertRaises(ValueError):
            o.check_replay({"x":1},{"x":2})
        with self.assertRaises(ValueError):
            o.check_replay({"x":float("nan")},{"x":1.})


if __name__=="__main__":
    unittest.main()
