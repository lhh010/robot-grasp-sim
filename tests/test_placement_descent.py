import json
from pathlib import Path
import unittest

import numpy as np
from robot_grasp.so101 import placement_descent as p


class PlacementDescentTests(unittest.TestCase):
    def test_midpoints_and_velocity(self):
        q=np.array([[0.,1.],[2.,-3.],[6.,9.]])
        path=p.slow_path(q)
        np.testing.assert_array_equal(path[::2],q)
        np.testing.assert_array_equal(np.diff(path,axis=0),np.repeat(np.diff(q,axis=0)/2,2,axis=0))
        self.assertEqual(len(path)-1,2*(len(q)-1))

    def test_delivery_censor_and_reference(self):
        phases=['lift','lift','carry','carry','place','place','place','place']
        trace=[[1+10*i,phase,0.2,0.5,0,50-i,0] for i,phase in enumerate(phases)]
        planned={'lift':20,'carry':40,'place':80}
        keep=np.ones(8,bool); keep[5]=False
        z=np.zeros((8,2)); g=np.zeros(8)
        packets,ref,kind,refs=p.delivered(trace,(keep,z,g),planned,82)
        # Sources 41, 51, 61, 71: 61 becomes usable at the endpoint itself.
        self.assertEqual([x['source'] for x in packets],[41])
        self.assertEqual(kind,'carry');self.assertEqual(ref,47.5)
        self.assertEqual(refs,[(21,48.),(31,47.)])
        keep[3]=False
        _,ref,kind,_=p.delivered(trace,(keep,z,g),planned,82)
        self.assertEqual(kind,'lift');self.assertEqual(ref,49.5)
        keep[0]=False
        _,ref,kind,_=p.delivered(trace,(keep,z,g),planned,82)
        self.assertIsNone(ref);self.assertEqual(kind,'missing')

    def test_two_high_never_bridges_gap(self):
        def packet(step,load,gap=50):
            return dict(source=step,usable=step+21,force_N=load,opening_mm=gap)
        x=[packet(101,[3,0]),packet(121,[3,0]),packet(131,[0,0],46),packet(141,[3,2.1],46),packet(151,[3,2.1],46)]
        hits=p.events(x,50)
        self.assertEqual(hits['two_high'],172)
        self.assertEqual(hits['bilateral_high'],162)
        self.assertEqual(hits['closure'],152)
        self.assertEqual(hits['imbalance'],122)
        self.assertIsNone(p.events(x,None)['closure'])

    def test_historical_archive(self):
        archive=p.ROOT/'history/summary.json'
        if archive.exists():
            z=p.historical()
            self.assertEqual(json.loads(archive.read_bytes()),json.loads(json.dumps(z)))
            self.assertEqual(z['n'],129)
            self.assertEqual(z['grouped']['early']['both_failed/not_released']['n'],13)
            self.assertEqual(z['grouped']['early']['both_failed/alarm_place']['n'],41)

    def test_seed_disjointness(self):
        self.assertTrue(set(p.SEEDS['dev']).isdisjoint(p.SEEDS['holdout']))
        self.assertEqual(len(p.jobs('dev')),24)
        self.assertEqual(len(p.jobs('holdout')),96)


if __name__=='__main__': unittest.main()
