"""Post-loss closed-loop abort ablation, preserving the physical scoring horizon."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import novel_actions as a
from robot_grasp.robots import novel_height_pick as pick
from robot_grasp.vision import novel_depth_proposals as vision

DIMS={"dev":((48,24,18),(53,25,19),(46,27,18),(55,33,22)),
      "holdout":((49,24,19),(56,26,20),(45,27,17),(54,31,21),(61,35,23))}
SEEDS={"dev":tuple(range(5931000,5931004)),"holdout":tuple(range(5930100,5930112))}
MODES=("shadow","stop","open","both")
ACTIVE=("lift","carry","place")
DELAY=20
RATE=.05
ACTION=3


class Detector:
    """Only delayed bilateral sensor magnitude and scheduled phase."""
    def __init__(self):
        self.queue={}
        self.high=self.low=0
        self.armed=False
        self.alarm=None

    def sample(self,step,phase,force):
        if step%10==0:
            # solved at step, observed after integration at step+1, plus 40 ms.
            self.queue[step+1+DELAY]=(step,phase,tuple(float(x) for x in force))

    def deliver(self,step,phase):
        packet=self.queue.pop(step,None)
        if packet is None or self.alarm is not None:
            return None
        src,stage,f=packet
        if stage not in ACTIVE or phase not in ACTIVE:
            self.high=self.low=0
            return None
        self.high=self.high+1 if min(f)>.01 else 0
        self.armed|=self.high>=3
        self.low=self.low+1 if self.armed and max(f)<=.01 else 0
        if self.low>=2:
            self.alarm=dict(sample_step=src,command_step=step,sample_phase=stage,command_phase=phase,force_N=list(f))
            return self.alarm
        return None


def ramp(last,target):
    return float(last+np.clip(target-last,-RATE,RATE))


class ExitTrial(a.ActionTrial):
    mode="shadow"

    def make_detector(self):
        return Detector()

    def execute(self,paths):
        self.detector=self.make_detector()
        self.prefix=hashlib.sha256()
        self.trigger=None
        self.changed=None
        self.first_command=None
        self.last_command=None
        self.command_steps=0
        self.abort=False
        self.arm_travel=0.
        original=self.arm.step
        def step(q,qd,effort):
            step_index=self.idx+1
            signal=self.detector.deliver(step_index,self.phase)
            if signal is not None:
                self.trigger=dict(**signal,prefix=self.prefix.hexdigest(),
                                  qpos=self.d.qpos[:self.arm.n].tolist(),
                                  gap_m=self.arm.opening(),
                                  previous_effort=float(self.d.ctrl[self.arm.n]))
                self.hold=self.d.qpos[:self.arm.n].copy()
                self.last_joint=self.hold.copy()
                self.abort=self.mode!="shadow"
            planned=q+self.arm.lead*qd
            prior=float(self.d.ctrl[self.arm.n])
            if self.abort:
                if self.mode in ("stop","both"):
                    q,qd=self.hold,np.zeros_like(q)
                if self.mode in ("open","both"):
                    desired=float(np.clip(150*(pick.OPEN-self.arm.opening()),-1.2,2.))
                    effort=ramp(prior,desired)
                if self.changed is None and (not np.array_equal(q+self.arm.lead*qd,planned) or
                    float(np.clip(effort,-1.2,2.))!=float(np.clip(self.stock_effort,-1.2,2.))):
                    self.changed=step_index
                self.command_steps+=1
            original(q,qd,effort)
            if self.abort:
                cur=self.d.qpos[:self.arm.n]
                self.arm_travel+=float(np.linalg.norm(cur-self.last_joint))
                self.last_joint=cur.copy()
                info=dict(step=step_index,phase=self.phase,ctrl=self.d.ctrl.tolist())
                if self.first_command is None:
                    self.first_command=info
                self.last_command=info
        def capture(q,qd,effort):
            self.stock_effort=effort
            step(q,qd,effort)
        self.arm.step=capture
        try:
            result=super().execute(paths)
        finally:
            self.arm.step=original
        result["nominal_success"]=result["success"]
        if self.abort:
            result["success"]=False
        self.exit=dict(trigger=self.trigger,aborted=self.abort,first_changed_step=self.changed,
                       first_command=self.first_command,last_command=self.last_command,
                       command_steps=self.command_steps,arm_travel_rad=self.arm_travel,
                       horizon_steps=self.idx+1)
        return result

    def contact_sample(self,phase):
        f,desk,bad=super().contact_sample(phase)
        self.detector.sample(self.idx,phase,f)
        if self.trigger is None:
            self.prefix.update(bytes.fromhex(pick.support.state_digest(self.d.qpos,self.d.qvel,self.d.ctrl)))
        return f,desk,bad


def fixtures(split):
    return tuple(vision.Fixture(f"{split}_{i}","box",dims) for i,dims in enumerate(DIMS[split]))


def run(split,indices,modes,out):
    out.mkdir(parents=True,exist_ok=True)
    for index in indices:
        item=fixtures(split)[index]
        m=vision.scene(item);pick.physics(m,m.geom("desk").id,m.geom("shape").id)
        d=mj.MjData(m);e=ExitTrial(item);rows=[]
        with mj.Renderer(m,height=vision.PIXELS,width=vision.PIXELS) as renderer:
            for seed in SEEDS[split]:
                obs=pick.observed_fixture(item,seed,m,d,renderer)
                values={}
                for mode in modes:
                    e.mode=mode
                    r=a.trial(e,obs,ACTION)
                    value=a.pack(e,r)
                    value["exit"]=e.exit if r["status"]=="executed" else None
                    values[mode]=value
                rows.append(dict(input=obs,values=values))
        integrity(rows,split,modes,(index,))
        (out/f"{item.key}.json.gz").write_bytes(gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
        print(split,item.key,"complete",flush=True)


def integrity(rows,split,modes,indices=None):
    if indices is None:
        indices=range(len(DIMS[split]))
    expected={(fixtures(split)[i].key,s) for i in indices for s in SEEDS[split]}
    assert len(rows)==len(expected) and {(r["input"]["identity"],r["input"]["seed"]) for r in rows}==expected
    for c in rows:
        assert set(c["values"])==set(modes)
        b=c["values"]["shadow"]
        for mode,x in c["values"].items():
            r=x["result"];br=b["result"]
            assert r["initial_hash"]==br["initial_hash"] and r["action"]==br["action"]==ACTION
            assert r["status"]==br["status"]
            if r["status"]!="executed":
                assert x["exit"] is None and not r["success"]
                continue
            assert x["exit"]["trigger"]==b["exit"]["trigger"]
            assert x["exit"]["horizon_steps"]==b["exit"]["horizon_steps"]
            assert r["nominal_success"]==bool(r["lift"] and r["release"]["released"] and r["placement"] and not r["collision"])
            assert r["placement"]==pick.support.placement(r["settle"],r["release"]["released"])
            if not x["exit"]["aborted"]:
                assert x==b
            else:
                t=x["exit"]["trigger"]
                assert t and not r["success"] and x["exit"]["first_changed_step"]>=t["command_step"]
                assert t["command_step"]==t["sample_step"]+1+DELAY


def metric(xs):
    r=[x["result"] for x in xs]
    ex=[x for x in xs if x["exit"] is not None]
    ret=a.metrics(r)
    ret.update(alarms=sum(x["exit"]["trigger"] is not None for x in ex),
               aborts=sum(x["exit"]["aborted"] for x in ex),
               loss=sum("loss_confirmed" in x["trace"]["events"] for x in ex),
               support_after_loss=sum("support_after_loss_confirmation" in x["trace"]["events"] for x in ex),
               mutual=sum("first_mutual" in x["trace"]["events"] for x in ex),
               high_load=sum(x["result"]["peak_finger_N"]>2. for x in ex))
    return ret


def compare(rows,mode):
    pairs=[(c["values"][mode],c["values"]["shadow"]) for c in rows]
    def labels(x):
        r=x["result"]
        ex=r["status"]=="executed"
        return bool(r["success"]),bool(r.get("collision",False)),bool(ex and not r["release"]["released"]),bool(ex and r["peak_finger_N"]>2.)
    left=[labels(x) for x,b in pairs];right=[labels(b) for x,b in pairs]
    out={}
    for i,k in enumerate(("strict","collision","release_failure","high_load")):
        out[k]=dict(new=sum(x[i] and not b[i] for x,b in zip(left,right)),
                    removed=sum(b[i] and not x[i] for x,b in zip(left,right)))
    out["false_abort"]=sum(x["exit"] is not None and x["exit"]["aborted"] and b["result"]["success"] for x,b in pairs)
    return out


def select(comparisons):
    qualified=[]
    for mode,c in comparisons.items():
        harms=("collision","release_failure","high_load")
        if c["strict"]["removed"] or any(c[k]["new"] for k in harms) or not any(c[k]["removed"] for k in harms):
            continue
        qualified.append(mode)
    return max(qualified,key=lambda m:tuple(comparisons[m][k]["removed"] for k in ("collision","release_failure","high_load"))+(-("open","stop","both").index(m),)) if qualified else None


def summarize(rows,split,modes):
    integrity(rows,split,modes)
    comparisons={m:compare(rows,m) for m in modes if m!="shadow"}
    return dict(split=split,n=len(rows),totals={m:metric([c["values"][m] for c in rows]) for m in modes},
                by_identity={i.key:{m:metric([c["values"][m] for c in rows if c["input"]["identity"]==i.key]) for m in modes} for i in fixtures(split)},
                comparisons=comparisons,selected=select(comparisons) if split=="dev" else None)


def load(path):
    return [r for f in sorted(path.glob("*.json.gz")) for r in json.loads(gzip.decompress(f.read_bytes()))]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=("dev","holdout"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--indices",nargs="+",type=int)
    p.add_argument("--read",type=Path)
    p.add_argument("--dev-summary",type=Path)
    ns=p.parse_args()
    modes=MODES
    if ns.split=="holdout":
        selected=json.loads(ns.dev_summary.read_text())["selected"]
        if selected is None or selected not in MODES[1:]:
            raise ValueError("No candidate qualified on development")
        modes=("shadow",selected)
    if ns.read:
        ns.out.mkdir(parents=True,exist_ok=True)
        summary=summarize(load(ns.read),ns.split,modes)
        (ns.out/"summary.json").write_text(json.dumps(summary,sort_keys=True,indent=2)+"\n")
    else:
        run(ns.split,ns.indices if ns.indices is not None else range(len(DIMS[ns.split])),modes,ns.out)


if __name__=="__main__":
    main()
