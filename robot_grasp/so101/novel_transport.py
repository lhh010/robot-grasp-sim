"""Frozen post-loss stop/open with paired fixed transport conditions."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import mujoco as mj

from robot_grasp.so101 import novel_exit as ex

DIMS={"dev":((46,23,19),(51,25,17),(57,29,20),(62,36,24)),
      "holdout":((52,24,17),(47,26,19),(58,28,21),(55,32,23),(64,37,25))}
SEEDS={"dev":tuple(range(5941000,5941004)),"holdout":tuple(range(5940100,5940112))}
CONDITIONS={"nominal":(0,20,()),"stress":(5,40,(4,5))}
MODES=tuple(f"{condition}_{mode}" for condition in CONDITIONS for mode in ("shadow","both"))
PACKET_COLUMNS=("source_step","available_step","scheduled_delivery_step","source_phase",
                "left_N","right_N","status","command_phase")


class TransportDetector(ex.Detector):
    """Fixed delay, deterministic drop mask; never equate missing with zero."""
    def __init__(self,phase=0,delay=20,drop=()):
        super().__init__()
        self.phase,self.delay,self.drop=phase,delay,tuple(drop)
        self.previous=None
        self.packets=[]
        self.gaps=0
        self.suppressed=0

    def sample(self,step,phase,force):
        if step%10!=self.phase:
            return
        ordinal=(step-self.phase)//10
        lost=ordinal%12 in self.drop
        row=[step,step+1,step+1+self.delay,phase,*map(float,force),
             "dropped" if lost else "pending",None]
        self.packets.append(row)
        if not lost:
            self.queue[row[2]]=row

    def deliver(self,step,phase):
        row=self.queue.pop(step,None)
        if row is None:
            return None
        src,_,_,stage,l,r,*_=row
        row[-2:]=["delivered",phase]
        if self.alarm is not None:
            return None
        if self.previous is not None and src-self.previous!=10:
            self.high=self.low=0
            self.gaps+=1
        self.previous=src
        if stage not in ex.ACTIVE or phase not in ex.ACTIVE:
            # Record gate suppression, not a counterfactual prediction of an alarm.
            if stage in ex.ACTIVE and phase not in ex.ACTIVE:
                self.suppressed+=1
            self.high=self.low=0
            return None
        self.high=self.high+1 if min(l,r)>.01 else 0
        self.armed|=self.high>=3
        self.low=self.low+1 if self.armed and max(l,r)<=.01 else 0
        if self.low>=2:
            self.alarm=dict(sample_step=src,command_step=step,sample_phase=stage,
                            command_phase=phase,force_N=[l,r])
            return self.alarm
        return None


class TransportTrial(ex.ExitTrial):
    condition="nominal"

    def make_detector(self):
        return TransportDetector(*CONDITIONS[self.condition])


def fixtures(split):
    return tuple(ex.vision.Fixture(f"{split}_{i}","box",dims) for i,dims in enumerate(DIMS[split]))


def pack(e,r):
    value=ex.a.pack(e,r)
    if r["status"]=="executed":
        value.update(exit=e.exit,packets=e.detector.packets,
                     gap_resets=e.detector.gaps,stage_suppressed_packets=e.detector.suppressed)
    else:
        value.update(exit=None,packets=None,gap_resets=None,stage_suppressed_packets=None)
    return value


def run(split,indices,out):
    out.mkdir(parents=True,exist_ok=True)
    for index in indices:
        item=fixtures(split)[index]
        m=ex.vision.scene(item)
        ex.pick.physics(m,m.geom("desk").id,m.geom("shape").id)
        d=mj.MjData(m)
        e=TransportTrial(item)
        rows=[]
        with mj.Renderer(m,height=ex.vision.PIXELS,width=ex.vision.PIXELS) as renderer:
            for seed in SEEDS[split]:
                obs=ex.pick.observed_fixture(item,seed,m,d,renderer)
                values={}
                for condition in CONDITIONS:
                    e.condition=condition
                    for mode in ("shadow","both"):
                        e.mode=mode
                        values[f"{condition}_{mode}"]=pack(e,ex.a.trial(e,obs,ex.ACTION))
                rows.append(dict(input=obs,values=values))
        integrity(rows,split,(index,))
        (out/f"{item.key}.json.gz").write_bytes(gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
        print(split,item.key,"complete",flush=True)


def check_packets(packets,horizon,phase,delay,drop):
    ticks=range(phase,horizon,10)
    if len(packets)!=len(ticks):
        raise ValueError("incomplete packet schedule")
    for ordinal,(tick,p) in enumerate(zip(ticks,packets)):
        delivery=tick+1+delay
        status="dropped" if ordinal%12 in drop else ("delivered" if delivery<horizon else "pending")
        if (len(p)!=len(PACKET_COLUMNS) or list(p[:3])!=[tick,tick+1,delivery]
                or p[6]!=status or (p[7] is not None)!=(status=="delivered")):
            raise ValueError(f"invalid packet at source step {tick}")


def integrity(rows,split,indices=None):
    if indices is None:
        indices=range(len(DIMS[split]))
    expected={(fixtures(split)[i].key,s) for i in indices for s in SEEDS[split]}
    assert len(rows)==len(expected) and {(r["input"]["identity"],r["input"]["seed"]) for r in rows}==expected
    for c in rows:
        v=c["values"]
        assert set(v)==set(MODES)
        ns,ss=v["nominal_shadow"],v["stress_shadow"]
        assert ns["result"]==ss["result"] and ns["trace"]==ss["trace"]
        for condition,(phase,delay,drop) in CONDITIONS.items():
            b,x=(v[f"{condition}_{mode}"] for mode in ("shadow","both"))
            br,r=b["result"],x["result"]
            assert r["initial_hash"]==br["initial_hash"] and r["action"]==br["action"]==ex.ACTION
            assert r["status"]==br["status"]
            if r["status"]!="executed":
                assert x==b and x["exit"] is None
                continue
            assert x["exit"]["trigger"]==b["exit"]["trigger"]
            assert x["exit"]["horizon_steps"]==b["exit"]["horizon_steps"]
            assert r["nominal_success"]==bool(r["lift"] and r["release"]["released"] and r["placement"] and not r["collision"])
            assert r["placement"]==ex.pick.support.placement(r["settle"],r["release"]["released"])
            if not x["exit"]["aborted"]:
                assert x==b
            else:
                t=x["exit"]["trigger"]
                assert t and not r["success"] and x["exit"]["first_changed_step"]>=t["command_step"]
                assert t["command_step"]==t["sample_step"]+1+delay
                step=t["command_step"]
                assert [p for p in b["packets"] if p[2]<=step]==[p for p in x["packets"] if p[2]<=step]
            for y in (b,x):
                check_packets(y["packets"],y["exit"]["horizon_steps"],phase,delay,drop)


def timing(b):
    if b["exit"] is None:
        return dict(classification="rejected")
    events=b["trace"]["events"]
    t=b["exit"]["trigger"]
    def tick(k):
        return int(events[k]["row"][0]) if k in events else None
    loss=tick("loss_start")
    desk=tick("support_after_loss_confirmation")
    mutual=tick("first_mutual")
    if loss is None or desk is None:
        return dict(classification="no_target_alarm" if t else "no_target_quiet")
    if not t:
        return dict(classification="missed",loss_step=loss,desk_step=desk,mutual_step=mutual,
                    stage_suppressed_packets=b["stage_suppressed_packets"])
    command=t["command_step"]
    cls="before_desk" if command<desk else ("after_desk_before_mutual" if mutual is not None and command<mutual else
         ("at_or_after_mutual" if mutual is not None else "after_desk_no_mutual"))
    return dict(classification=cls,loss_step=loss,desk_step=desk,mutual_step=mutual,
                command_step=command,after_loss_ms=2*(command-loss),
                before_desk_ms=2*(desk-command),before_mutual_ms=None if mutual is None else 2*(mutual-command))


def describe(rows):
    v=[c["values"] for c in rows]
    out=dict(n=len(v),totals={m:ex.metric([c[m] for c in v]) for m in MODES})
    for condition in CONDITIONS:
        b=f"{condition}_shadow"
        x=f"{condition}_both"
        comparisons=ex.compare([dict(values={"shadow":c[b],"both":c[x]}) for c in v],"both")
        timings=[timing(c[b]) for c in v]
        out[condition]=dict(comparison=comparisons,timing=dict(Counter(t["classification"] for t in timings)),
                            dropped=sum(sum(p[6]=="dropped" for p in c[b]["packets"] or []) for c in v),
                            sampled=sum(len(c[b]["packets"] or []) for c in v))
    return out


def summarize(rows,split):
    integrity(rows,split)
    out=describe(rows)
    out.update(split=split,
               by_identity={i.key:describe([c for c in rows if c["input"]["identity"]==i.key]) for i in fixtures(split)},
               by_seed={str(s):describe([c for c in rows if c["input"]["seed"]==s]) for s in SEEDS[split]},
               chronology=[dict(identity=c["input"]["identity"],seed=c["input"]["seed"],
                                **{k:timing(c["values"][f"{k}_shadow"]) for k in CONDITIONS}) for c in rows])
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=tuple(DIMS),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--indices",type=int,nargs="+")
    p.add_argument("--read",type=Path)
    ns=p.parse_args()
    if ns.read:
        ns.out.mkdir(parents=True,exist_ok=True)
        (ns.out/"summary.json").write_text(json.dumps(summarize(ex.load(ns.read),ns.split),sort_keys=True,indent=2)+"\n")
    else:
        run(ns.split,ns.indices if ns.indices is not None else range(len(DIMS[ns.split])),ns.out)


if __name__=="__main__":
    main()
