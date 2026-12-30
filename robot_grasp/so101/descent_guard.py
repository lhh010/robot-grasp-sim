"""Online, received-only early descent guard for the half-speed arm."""
from collections import Counter
import json
import lzma

import numpy as np

from robot_grasp.so101 import descent_timing as a

p,t = a.p,a.t
MODES = ("early_slow","guard")
SIZES = {"dev": ((37,39),(51,53)), "holdout": ((36,38),(38,40),(44,46),(54,56))}
SEEDS = {"dev": range(9081000,9081002), "holdout": range(9080100,9080108)}


def jobs(split):
    return [(split,s,w,h,k,m) for s in t.d.c.ARMS for w,h in SIZES[split]
            for k in SEEDS[split] for m in t.d.MASSES]


def eligible(ref,gap,forces):
    return (ref is not None and np.isfinite(gap) and np.isfinite(forces).all()
            and ref-gap>=3 and max(forces)<.25)


class Detector(t.d.n.v.Detector):
    def __init__(self,args,rule,planned,enabled):
        super().__init__(args,rule)
        self.carry=[]
        self.planned=planned
        self.enabled=enabled
        self.hit=None

    def update(self,trace,lift_end,place_end):
        super().update(trace,lift_end,place_end)
        if self.first is not None or self.hit is not None:
            return
        j=len(trace)-3
        if j<0 or not self.keep[j]:
            return
        src=trace[j]
        now=trace[-1][0]
        if src[0]+t.d.DELAY!=now:
            raise ValueError("packet clock mismatch")
        carry_end=self.planned["carry"]
        gap=float(src[5]+self.gap[j])
        if src[1]=="carry" and carry_end-100<src[0]<=carry_end:
            self.carry.append(gap)
        if (trace[-1][1]!="place" or src[1]!="place"
                or now+1>carry_end+(place_end-carry_end)//2):
            return
        ref_values=self.carry if len(self.carry)>=2 else self.lift
        ref=float(np.median(ref_values)) if len(ref_values)>=2 else None
        forces=np.maximum(0.,np.asarray(src[2:4])+self.noise[j])
        if eligible(ref,gap,forces):
            self.hit=dict(step=now,source_step=src[0],usable=now+1,phase="place",
                          source_phase="place",force_N=forces.tolist(),gap_mm=gap,
                          reference_mm=ref,reference="carry" if len(self.carry)>=2 else "lift")
            if self.enabled:
                self.first=dict(self.hit,guard=True)


class Trial(p.Trial):
    def measure_grip(self,obs,paths,mode):
        self.guard_enabled=mode=="guard"
        self.guard_prefix=None
        run=super().measure_grip(obs,paths,"early_slow")
        run["guard"]=dict(hit=self.det_carry.hit,prefix=self.guard_prefix,enabled=self.guard_enabled)
        return run

    def execute(self,paths):
        self.det_carry=Detector(self.scene_args,self.rule,self.planned,self.guard_enabled)
        return super().execute(paths)

    def contact_sample(self,phase):
        result=super().contact_sample(phase)
        if self.det_carry.hit and self.guard_prefix is None:
            self.guard_prefix=self.prefix_carry.hexdigest()
        return result


def replay(run,args):
    info=run["intervention"]
    plan=info["planned"]
    mid=plan["carry"]+(plan["place"]-plan["carry"])//2
    # The stock detector takes priority at the same arrival.
    cap=min(mid+1,(info["abort"] or {}).get("step",mid)+1)
    packets,ref,_,_=p.delivered(run["telemetry"]["trace"],t.d.n.v.channel(args),plan,cap)
    return next((x["usable"] for x in packets if eligible(ref,x["opening_mm"],x["force_N"])),None)


def case(row,args):
    if tuple(row["args"])!=tuple(args):
        raise ValueError("wrong assignment")
    x=dict(args=args,status=row["decision"]["status"])
    if not row["results"]:
        if row["decision"]["candidate"] is not None:
            raise ValueError("missing execution")
        return x
    pairs=[row["results"][m] for m in MODES]
    if len({(v["status"],v.get("path_hash")) for v in pairs})!=1:
        raise ValueError("changed plan")
    x["gate"]=pairs[0]["status"]
    if x["gate"]!="admitted":
        return x
    old,new=[a.run_of(row,m) for m in MODES]
    a.check_prefix(old,new,0)
    for m,r in zip(MODES,(old,new)):
        x[m]=dict(**a.outcome(r),jaw=r["telemetry"]["events"].get("jaw_collision"),
                  withdrawal=r["withdrawal"]["status"],safe=t.d.g.v.safe(r),gap_mm=1000*r["gap"])
    if old["guard"]["hit"]!=new["guard"]["hit"]:
        raise ValueError("unpaired trigger")
    hit=new["guard"]["hit"]
    if replay(old,args)!=(hit or {}).get("usable"):
        raise ValueError("received trigger replay")
    x["trigger"]=hit
    if not hit:
        if old["trajectory"]!=new["trajectory"] or x[MODES[0]]!=x["guard"]:
            raise ValueError("untriggered actuation")
    else:
        if not old["guard"]["prefix"] or old["guard"]["prefix"]!=new["guard"]["prefix"]:
            raise ValueError("changed pre-action state")
        info=new["intervention"]
        if not info["alarm"]["first"].get("guard") or info["abort"]["step"]!=hit["step"] or new["success"]:
            raise ValueError("guard not applied")
        commands=info["command"]
        if any(cmd["step"]<hit["usable"] for cmd in commands.values()):
            raise ValueError("premature action")
        x["commands"]=commands
    return x


def analyze(rows,expected):
    report=a.summarize(rows,expected,case,MODES,(("guard","early_slow"),),908)
    cases=[x for x in report["cases"] if "guard" in x]
    triggers=[x for x in cases if x["trigger"]]
    report["effects"]=dict(triggered=len(triggers),
            false_stops=sum(x["early_slow"]["success"] for x in triggers),
            protected=Counter(x["guard"]["withdrawal"] for x in triggers),
            safe={m:sum(x[m]["safe"] for x in cases) for m in MODES},
            jaw={m:sum(bool(x[m]["jaw"]) for x in cases) for m in MODES},
            other={m:sum(x[m]["collision"] and not x[m]["jaw"] for x in cases) for m in MODES})
    return report


def collect(task):
    path,args=task
    rows=[a.simulate(x,Trial,MODES) for x in args]
    for row,job in zip(rows,args):
        case(row,job)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(t.d.c.canonical(rows),preset=3))
    tmp.replace(path)


def history():
    result=[]
    physical=[]
    for row in a.shards(p.ROOT/"holdout"):
        run=a.run_of(row,"early_slow")
        predicted=replay(run,row["args"])
        if run["telemetry"]["events"].get("jaw_collision"):
            args=tuple(row["args"])
            retry=a.simulate(args,Trial,MODES)
            physical.append(dict(comparison=case(retry,args),raw=retry))
        result.append(dict(args=row["args"],strict=p.bounds.strict(run),trigger=predicted,
                           jaw=run["telemetry"]["events"].get("jaw_collision")))
    return dict(cases=result,physical=physical,triggered=sum(x["trigger"] is not None for x in result))


if __name__=="__main__":
    a.main(collect,jobs,analyze,history)
