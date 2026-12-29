import json
import lzma
from pathlib import Path
import unittest
import mujoco as mj
import numpy as np
from robot_grasp.so101 import jaw_constraint_audit as a
from robot_grasp.so101 import jaw_contact_components as comp

class JawConstraintAuditTests(unittest.TestCase):
    def test_moving_contact_time_sign_and_reconciliation(self):
        for cone in ("elliptic","pyramidal"):
            m=mj.MjModel.from_xml_string(f"""<mujoco><option integrator="implicitfast" timestep=".002" gravity="0 0 0" cone="{cone}"/>
                <worldbody><geom name="wall" type="box" pos=".1 0 0" size=".02 .1 .1"/>
                <body name="slide"><joint name="j" type="slide" axis="1 0 0" damping=".05"/>
                <geom name="pad" type="sphere" size=".02" mass=".1"/></body>
                <body name="free" pos="0 .3 0"><joint name="j2" type="slide" axis="1 0 0" damping=".05"/>
                <geom name="pad2" type="sphere" size=".02" mass=".1"/></body></worldbody>
                <actuator><motor joint="j"/><motor joint="j2"/></actuator></mujoco>""")
            d=mj.MjData(m);d.qpos[0]=.05;d.ctrl[:]=1.;dofs=np.array([0,1]);wall=m.geom("wall").id
            jaw={m.geom("pad").id,m.geom("pad2").id}
            moving=False;opposing=False
            for _ in range(150):
                t=float(d.time);before=d.qpos.copy();mj.mj_step(m,d)
                self.assertAlmostEqual(d.time-t,.002,places=12)
                # Geometry cache corresponds to pre-step position, not integrated qpos.
                self.assertAlmostEqual(d.xpos[m.body("slide").id,0],before[0],places=12)
                self.assertAlmostEqual(d.qfrc_actuator[1],1.)
                x=a.forces(m,d,dofs,jaw,wall,-1)
                self.assertLessEqual(x["reconciliation_max"],a.TOL)
                if not d.ncon and d.qpos[1]>before[1]:moving=True
                if x["groups_N"]["jaw_object"][0]<-.01:
                    self.assertAlmostEqual(x["groups_N"]["jaw_object"][1],0.)
                    self.assertTrue(any(p["wrench_local"][0]>0 for p in x["contacts"]))
                    opposing=True;break
            self.assertTrue(moving)
            self.assertTrue(opposing)

    def test_group_boundaries(self):
        self.assertEqual(a.contact_group(0,1,{0,1},2,3),"jaw_jaw")
        self.assertEqual(a.contact_group(2,0,{0,1},2,3),"jaw_object")
        self.assertEqual(a.contact_group(1,3,{0,1},2,3),"jaw_desk")
        self.assertEqual(a.contact_group(2,3,{0,1},2,3),"object_desk")

    def test_signed_normal_tangent_components(self):
        z=dict(axes_world=[[0,1,0],[0,-1,0]],contacts=[dict(group="jaw_object",
              bodies=["object","jaw_l"],frame=[[1,0,0],[0,1,0],[0,0,1]],
              wrench_local=[10,-2,0,0,0,0],jaw_N=[-2,0])])
        x=comp.decomposition(z)["groups"]["jaw_object"]
        self.assertEqual(x["normal_N"],[0,0])
        self.assertEqual(x["tangent_N"],[-2,0])
        np.testing.assert_array_equal(comp.opposing_component(x),[True,False])

    def test_rejection_denominator(self):
        r=dict(args=["holdout","box",57,58,6300100,145],status="clean_observation_reject",
               runs=[],observation_reject=dict(reason="missing_proposal",frame=2))
        a.verify(r);s,_=a.summarize([r])
        self.assertEqual(s["all"]["n"],1)
        self.assertEqual(s["all"]["counts"]["reject"],1)

    def test_archive(self):
        root=Path("experiments/jaw_constraint_audit")
        if not (root/"holdout/summary.json").exists():self.skipTest("archive pending")
        for split in ("dev","holdout","historical"):
            p=root/split
            if split=="historical":
                rows=json.loads(lzma.decompress((p/"replay.json.xz").read_bytes()))
                for r in rows:a.verify(r)
            else:rows=a.load(p,split)
            s,cases=a.summarize(rows)
            self.assertEqual(a.c.canonical(s),a.c.canonical(json.loads((p/"summary.json").read_bytes())))
            self.assertEqual(a.c.canonical(cases),a.c.canonical(json.loads((p/"cases.json").read_bytes())))
            self.assertEqual(a.c.canonical(comp.summarize(rows)),a.c.canonical(json.loads((p/"components.json").read_bytes())))

if __name__=="__main__":unittest.main()
