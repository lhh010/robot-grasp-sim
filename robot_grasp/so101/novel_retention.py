"""Observer-only low-box retention sweep, with solve and integrated state clocks."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots import novel_height_pick as pick
from robot_grasp.vision import novel_depth_proposals as vision

WIDTHS=(28,30,32,34,36)
SEEDS={"dev":tuple(range(5911000,5911004)), "holdout":tuple(range(5910100,5910112))}
LENGTH={"dev":46,"holdout":51}
LOSS_STEPS=10
COLUMNS=("step","phase","solve_s","integrated_s","left_q_m","right_q_m","left_v_mps","right_v_mps",
         "integrated_left_m","integrated_right_m","left_N","right_N","desk_N","jaw_mutual_N",
         "left_ctrl","right_ctrl","left_actuator_N","right_actuator_N",
         "object_hand_x_m","object_hand_y_m","object_hand_z_m","left_pad_inward_N","right_pad_inward_N",
         "left_proximal_N","right_proximal_N")
PHASES=("approach","lower","close","lift","carry","place","release","retreat")


def toward_object(normal, object_first, inward):
    return float(np.dot(-normal if object_first else normal, inward))


class Observed(pick.Trial):
    def __init__(self,item):
        super().__init__("so101",item)
        self.joints=self.m.body_jntadr[self.arm.fingers]
        self.dofs=self.m.jnt_dofadr[self.joints]
        self.signs=np.asarray(self.config.signs)
        self.patch={}
        for side,body in enumerate(self.arm.fingers):
            geoms=[g for g in range(self.m.ngeom) if self.m.geom_bodyid[g]==body
                   and self.m.geom_type[g]==mj.mjtGeom.mjGEOM_BOX and self.m.geom_contype[g]]
            assert len(geoms)==2
            for g in sorted(geoms,key=lambda g:self.m.geom_pos[g,2]):
                self.patch[g]=(side, "proximal" if self.m.geom_pos[g,2]<.03 else "distal")
        assert Counter(p[1] for p in self.patch.values())=={"proximal":2,"distal":2}

    def execute(self, paths):
        self.samples=[]
        self.events={}
        self.idx=-1
        self.phase_idx=-1
        self.last_phase=None
        self.last=None
        self.lift_count=0
        self.lift_seen=False
        self.low=[]
        self.lost=False
        self.patches=Counter()
        original=self.arm.step
        def step(q,qd,effort):
            self.pre=(float(self.d.time),self.d.qpos[self.arm.jaws].copy()*self.signs,
                      self.d.qvel[self.dofs].copy()*self.signs)
            original(q,qd,effort)
        self.arm.step=step
        try:
            result=super().execute(paths)
            self.finish_phase()
        finally:
            self.arm.step=original
        self.trace=dict(columns=COLUMNS, phases=PHASES,samples=self.samples,
                        events=self.events,patch_contact_steps=dict(self.patches))
        return result

    def finish_phase(self):
        if self.last is not None:
            if self.samples[-1][0]!=self.last[0]:
                self.samples.append(self.rounded(self.last))
            if self.last_phase=="release":
                self.events["release_end"]=self.detail

    @staticmethod
    def rounded(row):
        return [int(row[0]),int(row[1]),*[round(float(x),6) for x in row[2:]]]

    def contact_sample(self,phase):
        force,desk,bad=super().contact_sample(phase)
        d,m=self.d,self.m
        if phase!=self.last_phase:
            self.finish_phase()
            self.phase_idx+=1
        first=phase!=self.last_phase
        self.last_phase=phase
        self.idx+=1
        t,q,v=self.pre
        assert abs(d.time-t-pick.bench.DT)<1e-10
        pad=np.zeros(2)
        proximal=np.zeros(2)
        joint_force=np.zeros(2)
        mutual=0.
        contact=[]
        active=set()
        buf=np.empty(6)
        for j,c in enumerate(d.contact):
            if c.efc_address<0:
                continue
            a,b=map(int,c.geom)
            mj.mj_contactForce(m,d,j,buf)
            f=float(buf[0])
            if f<=0:
                continue
            ba,bb=map(int,m.geom_bodyid[[a,b]])
            if ba in self.arm.fingers and bb in self.arm.fingers and ba!=bb:
                mutual+=f
                if f>.01:
                    contact.append(dict(geoms=[a,b],normal_N=f,pos=c.pos.tolist(),normal_world=c.frame[:3].tolist(),kind="mutual"))
            if self.object_geom not in (a,b):
                continue
            g=b if a==self.object_geom else a
            if g not in self.patch:
                continue
            side,patch=self.patch[g]
            axis=-self.signs[side]*d.xaxis[self.joints[side]]
            projection=toward_object(c.frame[:3],a==self.object_geom,axis)
            joint_force[side]+=f
            if patch=="proximal":
                proximal[side]+=f
            else:
                pad[side]+=f*max(0.,projection)
            if f>.01:
                active.add(f"{side}_{patch}")
                contact.append(dict(geoms=[a,b],normal_N=f,pos=c.pos.tolist(),normal_world=c.frame[:3].tolist(),
                                    inward_cosine=projection,side=side,kind=patch))
        self.patches.update(active)
        assert np.allclose(joint_force,force,atol=1e-10,rtol=1e-10), (joint_force,force)
        hand=d.xmat[self.arm.hand].reshape(3,3)
        rel=hand.T@(d.xpos[self.body]-d.xpos[self.arm.hand])
        row=[self.idx,PHASES.index(phase),t,float(d.time),*q,*v,
             *(d.qpos[self.arm.jaws]*self.signs),*force,desk,mutual,*d.ctrl[self.arm.n:],
             *(d.qfrc_actuator[self.dofs]*self.signs),*rel,*pad,*proximal]
        self.last=row
        self.detail=dict(row=[float(x) for x in row],contacts=contact,
                         object_rotation_hand=(hand.T@d.xmat[self.body].reshape(3,3)).tolist())
        if first or self.idx%10==0:
            self.samples.append(self.rounded(row))
        if phase in ("lift","carry") and pick.lift_sample(self.initial_z,float(d.xpos[self.body,2]),force,desk):
            self.lift_count+=1
            if self.lift_count>=pick.LIFT_WINDOW and not self.lift_seen:
                self.lift_seen=True
                self.events["lift_confirmed"]=self.detail
        else:
            self.lift_count=0
        if phase not in ("release","retreat") and self.lift_seen and max(force)<=.01:
            if not self.low:
                self.low=[self.detail]
            elif len(self.low)<LOSS_STEPS:
                self.low.append(self.detail)
            if len(self.low)==LOSS_STEPS and not self.lost:
                self.lost=True
                self.events["loss_start"]=self.low[0]
                self.events["loss_confirmed"]=self.detail
        else:
            self.low=[]
        if self.lift_seen and phase not in ("release","retreat") and desk>.05:
            self.events.setdefault("support_before_release",self.detail)
        if self.lost and phase not in ("release","retreat") and desk>.05:
            self.events.setdefault("support_after_loss_confirmation",self.detail)
        if any(badrow["force_N"]>.01 and set(badrow["bodies"])==set(self.config.fingers) for badrow in bad):
            self.events.setdefault("first_mutual",self.detail)
        if phase=="release" and first:
            self.events["release_start"]=self.detail
        return force,desk,bad


def compact_result(result):
    return {k:v for k,v in result.items() if k not in ("settle","final_qpos")}


def row(e,obs):
    result=pick.trial(e,obs,"floor")
    trace=e.trace if result["status"]=="executed" else None
    return dict(input=obs,result=compact_result(result),trace=trace)


def items(split):
    return [vision.Fixture(f"{split}_w{w}","box",(LENGTH[split],w,18)) for w in WIDTHS]


def run(split):
    out=[]
    for item in items(split):
        m=vision.scene(item)
        pick.physics(m,m.geom("desk").id,m.geom("shape").id)
        d=mj.MjData(m)
        e=Observed(item)
        with mj.Renderer(m,height=vision.PIXELS,width=vision.PIXELS) as renderer:
            for seed in SEEDS[split]:
                obs=pick.observed_fixture(item,seed,m,d,renderer)
                out.append(row(e,obs))
        print(item.key,"complete",flush=True)
    return out


def replay(dev,holdout):
    out=[]
    for file,ids,seeds in [(dev,{"dev_0"},set(pick.DEV)),(holdout,{"holdout_0"},set(pick.HOLDOUT[:2]))]:
        data=json.loads(gzip.decompress(file.read_bytes()))
        archived={(r["identity"],r["seed"]):r for r in data["rows"] if r["arm"]=="so101" and r["policy"]=="floor"}
        for obs in data["inputs"]:
            if obs["identity"] not in ids or obs["seed"] not in seeds:
                continue
            item=vision.Fixture(obs["identity"],"box",tuple(obs["dimensions_mm"]))
            plain=pick.trial(pick.Trial("so101",item),obs,"floor")
            instrumented=Observed(item)
            observed=pick.trial(instrumented,obs,"floor")
            assert observed==plain
            assert observed==archived[(obs["identity"],obs["seed"])], (obs["identity"],obs["seed"])
            out.append(dict(input=obs,result=compact_result(observed),trace=instrumented.trace,parity=True))
        print(file,"replay complete",flush=True)
    assert len(out)==6
    return out


def summarize(rows):
    def group(rs):
        ex=[r for r in rs if r["result"]["status"]=="executed"]
        return dict(n=len(rs),executed=len(ex),status=dict(Counter(r["result"]["status"] for r in rs)),
                    strict=sum(r["result"]["success"] for r in rs),
                    lift=sum(r["result"]["lift"] for r in ex),
                    release=sum(r["result"]["release"]["released"] for r in ex),
                    placement=sum(r["result"]["placement"] for r in ex),
                    collision=sum(r["result"]["collision"] for r in ex),
                    first_mutual=Counter(PHASES[int(r["trace"]["events"]["first_mutual"]["row"][1])] for r in ex if "first_mutual" in r["trace"]["events"]),
                    loss=sum("loss_confirmed" in r["trace"]["events"] for r in ex),
                    support_before_release=sum("support_before_release" in r["trace"]["events"] for r in ex),
                    proximal=sum(any("proximal" in k for k in r["trace"]["patch_contact_steps"]) for r in ex),
                    peak_N=max((r["result"]["peak_finger_N"] for r in ex), default=None))
    return dict(total=group(rows),by_width={str(w):group([r for r in rows if r["input"]["dimensions_mm"][1]==w]) for w in sorted(set(r["input"]["dimensions_mm"][1] for r in rows))})


def integrity(rows,split):
    if split == "replay":
        expected = {("dev_0", s) for s in pick.DEV} | {("holdout_0", s) for s in pick.HOLDOUT[:2]}
        if any(r.get("parity") is not True for r in rows):
            raise ValueError("missing replay parity")
    else:
        expected={(i.key,s) for i in items(split) for s in SEEDS[split]}
    if len(rows)!=len(expected) or {(r["input"]["identity"],r["input"]["seed"]) for r in rows}!=expected:
        raise ValueError("incomplete or duplicate retention cohort")
    for r in rows:
        result=r["result"]
        trace=r["trace"]
        if result["status"]!="executed":
            assert trace is None and not result["success"]
            continue
        assert result["success"]==bool(result["lift"] and result["release"]["released"] and result["placement"] and not result["collision"])
        samples=trace["samples"]
        assert all(len(s)==len(COLUMNS) for s in samples)
        assert all(a[0]<b[0] for a,b in zip(samples,samples[1:]))
        assert all(abs(s[3]-s[2]-.002)<1e-8 for s in samples)
        ev=trace["events"]
        assert ("lift_confirmed" in ev)==result["lift"]
        if "loss_confirmed" in ev:
            assert ev["loss_confirmed"]["row"][0]-ev["loss_start"]["row"][0]==LOSS_STEPS-1


def write_split(out,rows,split):
    integrity(rows,split)
    out.mkdir(parents=True,exist_ok=True)
    for w in sorted(set(r["input"]["dimensions_mm"][1] for r in rows)):
        data=[r for r in rows if r["input"]["dimensions_mm"][1]==w]
        (out/f"w{w}.json.gz").write_bytes(gzip.compress(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    write_summary(out,rows)


def write_summary(out,rows):
    (out/"summary.json").write_text(json.dumps(summarize(rows),sort_keys=True,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("dev","holdout","replay"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--historical-dev",type=Path)
    p.add_argument("--historical-holdout",type=Path)
    p.add_argument("--read",type=Path)
    a=p.parse_args()
    if a.read:
        rows=[row for f in sorted(a.read.glob("w*.json.gz")) for row in json.loads(gzip.decompress(f.read_bytes()))]
        integrity(rows,a.split)
        a.out.mkdir(parents=True,exist_ok=True)
        write_summary(a.out,rows)
    else:
        rows=replay(a.historical_dev,a.historical_holdout) if a.split=="replay" else run(a.split)
        write_split(a.out,rows,a.split)


if __name__=="__main__":
    main()
