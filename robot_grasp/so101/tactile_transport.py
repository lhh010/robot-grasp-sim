"""v0.74 shadow-only equal-count packet loss and per-channel observability."""
import argparse
from base64 import b64decode
from collections import Counter,deque
from pathlib import Path
from unittest.mock import patch
import gzip
import json
import mujoco as mj
import numpy as np
from robot_grasp.so101 import mug_loss_shadow as old

SEEDS={"dev":tuple(range(5861000,5861004)),"holdout":tuple(range(5860100,5860112))}
PROFILES={"ideal":(0,"none"),"delay20":(10,"none"),"delay40":(20,"none"),
          "delay60":(30,"none"),"miss20":(10,"periodic"),"burst20":(10,"burst"),
          "stagger20":(10,"stagger")}
BLOCK=20
ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/"experiments/so101_mug_loss_shadow/rollouts.json.gz"


def schedule(start,n,offset,delay):
    if start is None:
        if n: raise ValueError("stream without acquisition clock")
        return [],0
    all_ticks=[start+i for i in range((offset-start)%10,n,10)]
    return [t for t in all_ticks if t+delay<start+n],len(all_ticks)


def drops(ticks,kind):
    """Pairs missing, same per-channel drop count as old periodic for every block."""
    periodic=[(t//10)%5==0 for t in ticks]
    if kind=="none":return [False]*len(ticks),[False]*len(ticks)
    if kind=="periodic":return periodic,periodic.copy()
    if kind not in ("burst","stagger"):raise ValueError("unknown loss profile")
    left=[];right=[]
    for i in range(0,len(ticks),BLOCK):
        b=periodic[i:i+BLOCK];n=len(b);k=sum(b)
        l=[j<k for j in range(n)]
        r=l if kind=="burst" else [((j-n//2)%n)<k for j in range(n)]
        left.extend(l);right.extend(r)
    return left,right


def detector(start,stream,ticks,delay,left,right):
    """No event/evaluator inputs; samples consumed only at arrival."""
    if not(len(ticks)==len(left)==len(right)):
        raise ValueError("packet manifest mismatch")
    if len(set(ticks))!=len(ticks) or any(b-a!=10 for a,b in zip(ticks,ticks[1:])):
        raise ValueError("fresh sample ticks must be consecutive scheduled observations")
    high=low=0;armed=load=gap=None
    recent=deque(maxlen=5);last_stage=None
    for t,l,r in zip(ticks,left,right):
        if l or r:
            high=low=0;recent.clear();last_stage=None
            continue
        value=int(stream[t-start]);mask=(value>>12)&3;stage=value>>14
        high=high+1 if mask==3 and stage<2 else 0
        if armed is None and high>=2:armed=t+delay
        low=low+1 if armed is not None and mask==0 else 0
        if load is None and low>=2:load=t+delay
        if last_stage!=stage:recent.clear()
        last_stage=stage
        recent.append(value&4095)
        if gap is None and len(recent)==5 and recent[0]-recent[-1]>=25:gap=t+delay
    return dict(load=load,gap=gap,armed=armed)


def replay(start,stream,offset,delay,kind):
    ticks,acquired=schedule(start,len(stream),offset,delay)
    l,r=drops(ticks,kind)
    result=detector(start,stream,ticks,delay,l,r)
    if kind in ("none","periodic"):
        if result!=old.alarms(start,stream,offset,delay,kind=="periodic"):
            raise RuntimeError("legacy detector parity failed")
    if kind=="stagger":
        union=[a or b for a,b in zip(l,r)]
        eq=detector(start,stream,ticks,delay,union,union)
        if any(result[k]!=eq[k] for k in ("armed","load")):
            raise RuntimeError("stagger/union bilateral parity failed")
        result["gap"]=None # no position-channel transport assumption
    def acquisition(t):return None if t is None else t-delay
    return dict(**result,load_acquired=acquisition(result["load"]),
                armed_acquired=acquisition(result["armed"]),gap_acquired=acquisition(result["gap"]),
                counts=dict(acquired=acquired,eligible=len(ticks),late=acquired-len(ticks),
                    left_absent=sum(l),right_absent=sum(r),both_absent=sum(a and b for a,b in zip(l,r)),
                    either_absent=sum(a or b for a,b in zip(l,r)),pairs=sum(not(a or b) for a,b in zip(l,r))))


class JawObserve:
    def reset(self,*args,**kwargs):
        self.jaw_hits=[];self.jaw_active=False
        super().reset(*args,**kwargs)

    def measure(self):
        super().measure()
        hit=None
        for i,c in enumerate(self.d.contact):
            if c.efc_address<0:continue
            a,b=map(int,c.geom)
            ba,bb=(int(self.m.geom_bodyid[k]) for k in (a,b))
            if ba==bb or ba not in self.arm.fingers or bb not in self.arm.fingers:continue
            w=np.zeros(6);mj.mj_contactForce(self.m,self.d,i,w)
            if w[0]>.01:
                hit=dict(tick=round(float(self.d.time)/.002),
                    stage=self.phase,geom=[self.m.geom(a).name,self.m.geom(b).name],normal_N=float(w[0]))
                break
        if hit is not None and not self.jaw_active:self.jaw_hits.append(hit)
        self.jaw_active=hit is not None

    def record(self):
        return dict(super().record(),jaw_hits=self.jaw_hits)


class Rule(JawObserve,old.Rule):pass
class Continuous(JawObserve,old.Continuous):pass


def job(args):
    # Reuse exact v0.52 action generation, adding only a read-only contact audit.
    with patch.object(old,"Rule",Rule),patch.object(old,"Continuous",Continuous):
        return old.job(args)


def archive_parity(path=ARCHIVE):
    rows=old.w.read(path)
    if len(rows)!=len(old.SEEDS)*len(old.MODES) or {(r["seed"],r["mode"]) for r in rows}!={(s,m) for s in old.SEEDS for m in old.MODES}:
        raise ValueError("incomplete archive")
    n=0
    for row in rows:
        stream=np.frombuffer(b64decode(row["stream"],validate=True),dtype="<u2")
        for phase in range(10):
            for delay,missing in old.PROFILES.values():
                replay(row["start_tick"],stream,phase,delay,"periodic" if missing else "none")
                n+=1
    return n


def events(row):
    ev=old.event_ticks(row)
    hits=row["jaw_hits"]
    after=[h["tick"] for h in hits if ev["loss"] is not None and h["tick"]>ev["loss"]]
    return {**ev,"first_jaw":hits[0]["tick"] if hits else None,"jaw":min(after) if after else None}


def lead(ev,endpoint,t):
    return (2*(ev[endpoint]-t) if t is not None and ev["loss"] is not None
            and ev[endpoint] is not None and ev["loss"]<=t<ev[endpoint] else None)


def target(ev,endpoint):
    return ev["loss"] is not None and ev[endpoint] is not None and ev["loss"]<ev[endpoint]


def summarize_group(detail):
    out=dict(n=len(detail),strict=sum(r["strict"] for r in detail),
        unique_seeds=len({r["seed"] for r in detail}),
        targets={e:sum(target(r["events"],e) for r in detail) for e in ("desk","jaw","collision","damage")},
        profiles={})
    for name in PROFILES:
        result={"transport":dict(sum_counts(detail,name))}
        for signal in (("load",) if name=="stagger20" else ("load","gap")):
            p={}
            for endpoint in ("desk","jaw","collision","damage"):
                flags=[];leads=[]
                for r in detail:
                    ev=r["events"]
                    if not target(ev,endpoint):continue
                    ls=[lead(ev,endpoint,a[signal]) for a in r["profiles"][name]]
                    flags.append([x is not None for x in ls]);leads.extend(x for x in ls if x is not None)
                p[endpoint]=dict(targets=len(flags),all_phases=sum(all(x) for x in flags),
                    any_phase=sum(any(x) for x in flags),phase_hits=sum(sum(x) for x in flags),
                    per_phase=[sum(x[i] for x in flags) for i in range(10)],
                    lead_ms=[min(leads),max(leads)] if leads else None)
            p["strict_false_any"]=sum(r["strict"] and any(a[signal] is not None for a in r["profiles"][name]) for r in detail)
            p["strict_false_phases"]=sum(sum(a[signal] is not None for a in r["profiles"][name]) for r in detail if r["strict"])
            p["preloss_any"]=sum(r["events"]["loss"] is not None and any(
                a[signal] is not None and a[signal]<r["events"]["loss"] for a in r["profiles"][name]) for r in detail)
            if signal=="load":
                p["unarmed_any"]=sum(any(a["armed"] is None for a in r["profiles"][name]) for r in detail)
            result[signal]=p
        out["profiles"][name]=result
    paired={}
    for endpoint in ("desk","jaw","collision","damage"):
        c=Counter()
        for r in detail:
            e=r["events"]
            if not target(e,endpoint):continue
            for a,b in zip(r["profiles"]["miss20"],r["profiles"]["burst20"]):
                aa=lead(e,endpoint,a["load"]) is not None;bb=lead(e,endpoint,b["load"]) is not None
                c.update(assigned=1,gain=bb and not aa,loss=aa and not bb,both=aa and bb,neither=not aa and not bb)
        paired[endpoint]=c
    out["periodic_to_burst_phase_pairs"]=paired
    return out


def sum_counts(detail,name):
    cnt=Counter()
    for row in detail:
        for a in row["profiles"][name]:cnt.update(a["counts"])
    return cnt


def analyze(rows,split):
    by={(r["seed"],r["mode"]):r for r in rows}
    if len(rows)!=len(by) or set(by)!={(s,m) for s in SEEDS[split] for m in old.MODES}:
        raise ValueError("incomplete cohort")
    detail=[];integrity=Counter()
    for s in SEEDS[split]:
        for mode in old.MODES:
            row=by[s,mode];ref=by[s,"actor"]
            if any(row[k]!=ref[k] for k in ("start","yaw","pose_error_m_deg")):
                raise ValueError("unpaired fixture")
            stream=np.frombuffer(b64decode(row["stream"],validate=True),dtype="<u2")
            if np.any(stream>>14>2):raise ValueError("invalid phase")
            profiles={name:[replay(row["start_tick"],stream,p,*spec) for p in range(10)]
                      for name,spec in PROFILES.items()}
            for a,b,c in zip(profiles["miss20"],profiles["burst20"],profiles["stagger20"]):
                q,w,z=(x["counts"] for x in (a,b,c))
                for k in ("eligible","left_absent","right_absent"):
                    if q[k]!=w[k] or q[k]!=z[k]:raise RuntimeError("unmatched per-channel loss")
                if q["pairs"]!=w["pairs"]:raise RuntimeError("unmatched joint loss")
                integrity.update(matched_phases=1)
            detail.append(dict(seed=s,mode=mode,strict=bool(row["strict"]),events=events(row),
                               stream_ticks=len(stream),profiles=profiles))
    archived=archive_parity()
    return dict(split=split,integrity=dict(integrity,archive_parity=archived),gate=True,
        profiles=PROFILES,all=summarize_group(detail),
        by_mode={m:summarize_group([r for r in detail if r["mode"]==m]) for m in old.MODES}),detail


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--read",type=Path);p.add_argument("--dev-summary",type=Path);a=p.parse_args()
    if a.split=="holdout":
        d=json.loads(a.dev_summary.read_text()) if a.dev_summary else {}
        if d.get("split")!="dev" or not d.get("gate"):p.error("development integrity required")
    if a.read:rows=old.w.read(a.read)
    else:
        inp=old.w.r.inputs();seeds=SEEDS[a.split]
        rows=old.w.r.ct.flatten(job,[(seeds[j:j+1],*inp) for j in range(len(seeds))],a.workers)
    counts,detail=analyze(rows,a.split);a.out.mkdir(parents=True,exist_ok=True)
    for name,record in (("rollouts",rows),("summary",counts),("detail",detail)):
        old.w.r.ct.write_json(a.out/(name+".json"),record)


if __name__=="__main__":main()
