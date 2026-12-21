"""Causal simulator observation replay with delay and missing-packet controls."""
import argparse
from base64 import b64decode, b64encode
from collections import deque
from pathlib import Path

import numpy as np

from robot_grasp.so101 import mug_force_window as w

SEEDS=tuple(range(5640100,5640124))
MODES={"rule":None,"actor":None,"floor44":.44,"floor46":.46}
PHASE={"lift":0,"carry":1,"place":2}
PROFILES={"ideal":(0,False),"delay20":(10,False),"delay40":(20,False),
          "delay60":(30,False),"miss20":(10,True)}


def packet(force,gap,phase):
    mask=int(force[0]>.01)+2*int(force[1]>.01)
    q=int(np.clip(round(gap/.00002),0,4095))
    return q | (mask<<12) | (PHASE[phase]<<14)


class Observe:
    def reset(self,seed,noisy=False):
        super().reset(seed,noisy)
        self.stream=[]
        self.start_tick=None

    def measure(self):
        super().measure()
        if self.phase not in PHASE:
            return
        tick=round(float(self.d.time)/.002)
        if self.start_tick is None:
            self.start_tick=tick
        if tick!=self.start_tick+len(self.stream):
            raise ValueError("Noncontiguous observation clock")
        self.stream.append(packet(self.force,self.arm.opening(),self.phase))

    def record(self):
        return dict(super().record(),start_tick=self.start_tick,
                    stream=b64encode(np.asarray(self.stream,dtype="<u2").tobytes()).decode("ascii"))


class Rule(Observe,w.WindowTrial):
    pass


class Continuous(Observe,w.WindowContinuous):
    pass


def alarms(start,stream,offset,delay,missing):
    """Input contains only commanded stage, sample tick, observed loads and gap."""
    found={"load":None,"gap":None}
    armed=None
    high=low=0
    recent=deque(maxlen=5)
    last_stage=None
    if start is None:
        return dict(found,armed=armed)
    for i in range((offset-start)%10,len(stream),10):
        t=start+i
        if i+delay>=len(stream):
            break # packet arrives at/after release or terminal abort
        if missing and (t//10)%5==0:
            high=low=0
            recent.clear()
            last_stage=None
            continue
        b=int(stream[i])
        mask=(b>>12)&3
        stage=b>>14
        high=high+1 if mask==3 and stage<2 else 0
        if armed is None and high>=2:
            armed=t+delay
        low=low+1 if armed is not None and mask==0 else 0
        if found["load"] is None and low>=2:
            found["load"]=t+delay
        if last_stage!=stage:
            recent.clear()
        last_stage=stage
        recent.append(b&4095)
        if found["gap"] is None and len(recent)==5 and recent[0]-recent[-1]>=25:
            found["gap"]=t+delay
    return dict(found,armed=armed)


def event_ticks(row):
    e=row["events"]
    ts=lambda name: round(e[name]["t"]/.002) if name in e else None
    onset=round(e["both_off"]["onset"]["t"]/.002) if "both_off" in e else None
    return dict(loss=onset,desk=ts("desk_after_air"),collision=ts("collision"),damage=ts("damage"))


def job(args):
    seeds,source,local,fit=args
    r=w.r
    env=Continuous(r.ct.TARGET,"mug")
    fixed=Rule(r.ct.TARGET,"mug")
    rows=[]
    for s in seeds:
        fixed.reset(s,True)
        list(fixed.run(r.RULE))
        rows.append(dict(fixed.record(),mode="rule"))
        env.reset(s,True)
        ob=env.observe()
        ctx=r.ct.context(r.ct.TARGET,"mug",ob["pick_xy_m"],ob["yaw_deg"])
        x=r.ct.infer(ctx,{"source":source,"actor":local},"actor")
        a,_=r.yr.adjust(ctx,"mug",x,fit,source,local)
        for mode in ("actor","floor44","floor46"):
            env.reset(s,True)
            env.evaluate(w.command(a,MODES[mode]))
            rows.append(dict(env.record(),mode=mode))
    return rows


def analyze(rows):
    by={(r["seed"],r["mode"]):r for r in rows}
    if len(by)!=len(rows) or by.keys()!={(s,m) for s in SEEDS for m in MODES}:
        raise ValueError("Incomplete holdout")
    counts={}
    detailed=[]
    for s in SEEDS:
        for mode in MODES:
            row=by[s,mode]
            r0=by[s,"actor"]
            if any(row[k]!=r0[k] for k in ("start","yaw","pose_error_m_deg")):
                raise ValueError("Unpaired fixture")
            ev=event_ticks(row)
            target=ev["loss"] is not None and ev["desk"] is not None and ev["loss"]<ev["desk"]
            stream=np.frombuffer(b64decode(row["stream"],validate=True),dtype="<u2")
            profiles={n:[alarms(row["start_tick"],stream,p,*d) for p in range(10)] for n,d in PROFILES.items()}
            detailed.append(dict(seed=s,mode=mode,strict=row["strict"],target=target,events=ev,profiles=profiles))
    for mode in MODES:
        seq=[v for v in detailed if v["mode"]==mode]
        counts[mode]=dict(n=len(seq),strict=sum(r["strict"] for r in seq),
                          targets=sum(r["target"] for r in seq),profiles={})
        for n in PROFILES:
            dst=counts[mode]["profiles"].setdefault(n,{})
            for k in ("load","gap"):
                target_flags=[]
                leads={e:[] for e in ("desk","collision","damage")}
                false_any=early_any=unarmed=0
                for r in seq:
                    vals=[a[k] for a in r["profiles"][n]]
                    e=r["events"]
                    available=[a for a in vals if a is not None]
                    false_any+=bool(r["strict"] and available)
                    unarmed+=bool(k=="load" and any(a["armed"] is None for a in r["profiles"][n]))
                    if not r["target"]:
                        continue
                    flags=[v is not None and e["loss"]<=v<e["desk"] for v in vals]
                    target_flags.append(flags)
                    early_any+=any(v<e["loss"] for v in available)
                    for dest in leads:
                        leads[dest].extend(2*(e[dest]-v) for v in available
                                           if e[dest] is not None and e["loss"]<=v<e[dest])
                dst[k]=dict(all_phases=sum(all(x) for x in target_flags),any_phase=sum(any(x) for x in target_flags),
                            per_phase=[sum(x[p] for x in target_flags) for p in range(10)],
                            false_any=false_any,early_any=early_any,unarmed_any=unarmed,
                            lead_ms={name:[min(x),max(x)] if x else None for name,x in leads.items()})
    return counts,detailed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.read:
        rows=w.read(a.read)
    else:
        inp=w.r.inputs()
        rows=w.r.ct.flatten(job,[(SEEDS[j:j+3],*inp) for j in range(0,len(SEEDS),3)],a.workers)
        w.r.ct.write_json(a.out/"rollouts.json",rows)
    counts,detail=analyze(rows)
    w.r.ct.write_json(a.out/"summary.json",counts)
    w.r.ct.write_json(a.out/"alerts.json",detail)


if __name__=="__main__":
    main()
