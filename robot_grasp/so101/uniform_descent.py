"""Uniformly resample admitted descent commands without a mid-path speed jump."""
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import descent_timing as a

p,t = a.p,a.t
STEPS = {"early":575,"uniform863":863,"uniform1007":1007,"early_slow":1150}
MODES = tuple(STEPS)
SIZES = {"dev": ((39,41),(52,54)), "holdout": ((36,38),(42,44),(49,51),(55,57))}
SEEDS = {"dev":range(9091000,9091002),"holdout":range(9090100,9090106)}
PAIRS = tuple((k,"early_slow") for k in MODES if k!="early_slow")


def jobs(split):
    return [(split,s,w,h,k,m) for s in t.d.c.ARMS for w,h in SIZES[split]
            for k in SEEDS[split] for m in t.d.MASSES]


def resample(path,n):
    if len(path)<2 or n<len(path)-1 or not np.isfinite(path).all():
        raise ValueError("invalid resampling input")
    pos=np.linspace(0.,len(path)-1,n+1)
    left=np.minimum(pos.astype(int),len(path)-2)
    frac=(pos-left)[:,None]
    out=(1-frac)*path[left]+frac*path[left+1]
    if not np.array_equal(out[[0,-1]],path[[0,-1]]):
        raise ValueError("endpoint drift")
    return out


def diagnostics(arm,path,new):
    vel=np.diff(new,axis=0)/.002
    cmd=new[1:]+arm.lead*vel
    margin=min(float(np.minimum(x-arm.lo,arm.hi-x).min()) for x in (new,cmd))
    if not np.isfinite(margin) or margin<0:
        raise ValueError("out of joint range")
    grid=np.linspace(0,len(path)-1,len(new))
    errors=[np.max(np.abs(np.interp(np.arange(len(path)),grid,axis)-old))
            for axis,old in zip(new.T,path.T)]
    return dict(margin=margin,max_speed=float(np.abs(vel).max()),error=float(max(errors)))


def desk_check(trial,path):
    geom=t.f.p.pick.pre.Geometry(trial)
    minimum=.1
    for width in (0.,t.f.p.pick.OPEN):
        for i in sorted(set(range(0,len(path),t.f.p.pick.pre.STRIDE))|{len(path)-1}):
            geom.set(path[i],width)
            distance=geom.distance("desk",i)["distance_m"]
            if not np.isfinite(distance) or distance<0:
                raise ValueError("unaccepted table clearance")
            minimum=min(minimum,float(distance))
    return minimum


class Trial(p.Trial):
    def measure_grip(self,obs,paths,mode):
        original=dict(paths)["place"]
        if len(original)!=576:
            raise ValueError("unexpected path schedule")
        if mode=="early_slow":
            path=p.slow_path(original)
        elif mode=="early":
            path=original
        else:
            path=resample(original,STEPS[mode])
        stats=diagnostics(self.arm,original,path)
        stats["min_desk"]=desk_check(self,path)
        paths=[(phase,path if phase=="place" else q) for phase,q in paths]
        run=super().measure_grip(obs,paths,"early")
        run["timing"]=stats
        return run


def case(row,args):
    if tuple(row["args"])!=args:
        raise ValueError("wrong assignment")
    x=dict(args=args,status=row["decision"]["status"])
    if not row["results"]:
        if row["decision"]["candidate"] is not None:
            raise ValueError("missing executions")
        return x
    if set(row["results"])!=set(MODES):
        raise ValueError("missing lane")
    routes={(r["status"],r.get("path_hash")) for r in row["results"].values()}
    if len(routes)!=1:
        raise ValueError("inconsistent routes")
    x["gate"]=routes.pop()[0]
    if x["gate"]!="admitted":
        return x
    old=a.run_of(row,"early")
    for m in MODES:
        r=a.run_of(row,m)
        a.check_prefix(old,r,STEPS[m]-575)
        x[m]=dict(**a.outcome(r),**r["timing"])
    return x


def analyze(rows,expected):
    result=a.summarize(rows,expected,case,MODES,PAIRS,909)
    pairs=[x for x in result["cases"] if "early_slow" in x]
    result["path_stats"]={m:{k:op((x[m][k] for x in pairs),default=None)
                             for k,op in (("error",max),("max_speed",max),("margin",min),("min_desk",min))}
                          for m in MODES}
    return result


def collect(task):
    path,args=task
    rows=[a.simulate(x,Trial,MODES) for x in args]
    for x,arg in zip(rows,args):
        case(x,arg)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(t.d.c.canonical(rows),preset=3))
    tmp.replace(path)


def history():
    root=Path("experiments/descent_timing/holdout")
    old=a.summarize(a.shards(root),a.jobs("holdout"))
    return old["total"]["changes"]["tail_vs_early_slow"]


if __name__=="__main__":
    a.main(collect,jobs,analyze,history)
