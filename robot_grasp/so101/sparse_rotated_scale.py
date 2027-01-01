"""Reduced virtual query budget and conservative rotated-region uncertainty audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import rotated_scale as prior

r = prior.r
ROOT = Path("experiments/sparse_rotated_scale")
SEEDS = {"dev": range(9821000, 9821004), "holdout": range(9822000, 9822006)}
OBJECTS = {"dev": (("box", 36, 43), ("box", 51, 58), ("cylinder", 45, 54)),
           "holdout": (("box", 37, 44), ("box", 46, 53), ("box", 53, 61),
                       ("cylinder", 42, 48), ("cylinder", 48, 57))}
POSES = tuple(product((-6, 6), (-9, 9), (-24, -12, 12, 24)))
N = len(prior.AXIAL)
CORNER_IDS = tuple(prior.EDGE_READS+i*16+j for i in range(4) for j in (0,5,10,15))
MODES = ("full", "sparse", "fault", "missing")
MAX_SLOPE = .65
COORD_ALLOW = 1.0
EPS = COORD_ALLOW*(1+MAX_SLOPE)
MARGIN = 3.
MAX_READS = 132


def jobs(split):
    return [(split,s,w,h,k,m,1.) for k in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in (135,155)]


def clip(poly, a, b, c):
    """Keep a*m+b*intercept <= c in a bounded convex polygon."""
    result=[]
    for p,q in zip(poly,np.roll(poly,-1,axis=0),strict=True):
        u,v=a*p[0]+b*p[1]-c,a*q[0]+b*q[1]-c
        if u<=0:
            result.append(p)
        if (u<=0)!=(v<=0):
            result.append(p+(q-p)*(u/(u-v)))
    return np.asarray(result,dtype=float).reshape(-1,2)


class Reader:
    """Only queried indices are disclosed to the candidate; count repeat reads too."""
    def __init__(self, first, second, *, fault_line=None, missing=False):
        self.first,self.second=np.asarray(first),np.asarray(second)
        self.calls=[]
        self.fault_line=fault_line
        self.missing=missing
        self.touched=False

    def read(self,i,repeat=False):
        self.calls.append((i,repeat))
        value=float((self.second if repeat else self.first)[i])
        if self.missing and len(self.calls)==1:
            return None
        if (not repeat and not self.touched and self.fault_line is not None
                and i==self.fault_line*N+(N-1)//2):
            self.touched=True
            value=100-value
        if not np.isfinite(value):
            return None
        if value>80:
            return True
        if value<20:
            return False
        return None


def bracket(reader, line):
    lo,hi=0,N-1
    start=line*N
    if reader.read(start) is not True or reader.read(start+hi) is not False:
        return None
    while hi-lo>1:
        mid=(lo+hi)//2
        v=reader.read(start+mid)
        if v is None:
            return None
        if v:
            lo=mid
        else:
            hi=mid
    # Independently re-query final endpoints, rather than trusting the binary path.
    if reader.read(start+lo,True) is not True or reader.read(start+hi,True) is not False:
        return None
    return start+lo,start+hi


def fit_bounds(xy,reader):
    if xy.shape!=(prior.EDGE_READS+prior.CORNER_READS,2) or not np.isfinite(xy).all():
        return None
    faces=[]
    for f,(axis,sign) in enumerate(prior.FACES):
        poly=np.array([[-MAX_SLOPE,0.],[MAX_SLOPE,0.],[MAX_SLOPE,80.],[-MAX_SLOPE,80.]])
        for j in range(3):
            pair=bracket(reader,f*3+j)
            if pair is None:
                return None
            lo,hi=pair
            if sign*(xy[hi,axis]-xy[lo,axis])<=0 or sign*(xy[hi,axis]-xy[lo,axis])>4:
                return None
            # High: b+m*t >= s*x-EPS; low: b+m*t <= s*x+EPS.
            t=xy[lo,1-axis]; x=sign*xy[lo,axis]
            poly=clip(poly,-t,-1,-x+EPS)
            t=xy[hi,1-axis]; x=sign*xy[hi,axis]
            poly=clip(poly,t,1,x+EPS)
            if len(poly)==0:
                return None
        faces.append(poly.tolist())
    return faces


def ranges(points,faces,margin=0):
    """Lower bound across all feasible edge lines, with Euclidean margin."""
    points=np.asarray(points)
    lower=[];upper=[]
    for (axis,sign),poly in zip(prior.FACES,faces,strict=True):
        m,b=np.asarray(poly).T
        residual=b+points[:,1-axis,None]*m-sign*points[:,axis,None]
        lower.append(np.min(residual-margin*np.sqrt(1+m*m),axis=1))
        # Called for corner consistency with margin=0 only; linear maximum.
        upper.append(np.max(residual,axis=1))
    return np.stack(lower,axis=1),np.stack(upper,axis=1)


def corners(xy,reader,faces):
    if faces is None:
        return None
    low,high=ranges(xy[list(CORNER_IDS)],faces)
    inside=np.all(low>0,axis=1)
    outside=np.any(high<0,axis=1)
    if not np.any(inside) or not np.any(outside):
        return None
    for j,i in enumerate(CORNER_IDS):
        vote=reader.read(i)
        if vote is None or (inside[j] and not vote) or (outside[j] and vote):
            return None
    return faces


def sparse(xy,first,second,*,fault_line=None,missing=False):
    reader=Reader(first,second,fault_line=fault_line,missing=missing)
    bound=corners(xy,reader,fit_bounds(xy,reader))
    return dict(bound=bound,reads=len(reader.calls),fault_seen=reader.touched)


def device(xy,loads,seed):
    # True pose and physical probe support stay in the sensor simulator.
    rng=np.random.default_rng([982,seed])
    p=xy+rng.uniform(-.5,.5,xy.shape)
    first=loads+rng.normal(0,2,len(loads))
    second=loads+rng.normal(0,2,len(loads))
    full=prior.verify_corners(p,first,prior.fit(p,first))
    return dict(full=full,sparse=sparse(p,first,second),
                fault=sparse(p,first,second,fault_line=seed%12),
                missing=sparse(p,first,second,missing=True))


def evaluate(row,devices):
    depth=prior.codec.decode(row["depth"])
    if prior.codec.sha(depth)!=row["frames"][0]:
        raise ValueError("invalid depth trace")
    if row.get("gate")!="admitted":
        return dict(args=row["args"],poses=[dict(pose=p,raw={"light":None},excluded_g=0.,oracle_margin=None,**{m:None for m in MODES}) for p in POSES])
    if (len(row["contacts"])!=row["plan"]["approach"] or
            r.sensor.region_trace(row["contacts"])!=(row["scale"],row["full"])
            or not np.allclose(row["drive100"],.95,atol=1e-9,rtol=0)):
        raise ValueError("record or drive mismatch")
    points=prior.footprint(depth)
    outputs=[]
    for pose,dev in zip(POSES,devices,strict=True):
        scale=prior.integrate(row["contacts"],pose)
        estimate=r.table_scale.decide(*r.table_scale.sample(dict(args=row["args"],scale=scale),"stress"),
                                      row["plan"]["approach"])
        result=dict(pose=pose,raw=estimate,excluded_g=float(np.median(np.subtract(row["full"],scale)[20:70])),
                    oracle_margin=None if points is None else float(np.min(prior.actual_gap(points,pose))))
        result["full"]=estimate["light"] if points is not None and dev["full"] is not None and np.min(prior.fitted_gap(points,dev["full"]))>=MARGIN else None
        for mode in MODES[1:]:
            bound=dev[mode]["bound"]
            allowed=points is not None and bound is not None and np.min(ranges(points,bound,MARGIN)[0])>=0
            result[mode]=estimate["light"] if allowed else None
        outputs.append(result)
    return dict(args=row["args"],poses=outputs)


def summarize(cases,mode):
    by_pose=[]
    for i,pose in enumerate(POSES):
        records=[(c["args"][-2],c["poses"][i]) for c in cases]
        z=r.table_scale.counts([(m,x[mode]) for m,x in records])
        z["leaked_partial"]=sum(x[mode] is True and x["excluded_g"]>5 for _,x in records)
        z["outside_margin_light"]=sum(x[mode] is True and (x["oracle_margin"] is None or x["oracle_margin"]<MARGIN) for _,x in records)
        by_pose.append(dict(pose=pose,**z))
    totals={k:sum(z[k] for z in by_pose) for k in ("light","heavy_as_light","missing","leaked_partial","outside_margin_light")}
    return dict(**totals,by_pose=by_pose)


def coverage(cases):
    """Oracle decomposition for reporting only; exclusive categories for true light."""
    c=dict(outside=0,inside_estimate_not_light=0,inside_sparse_abstain=0,inside_sparse_light=0,outside_sparse_light=0)
    for row in cases:
        if row["args"][-2]!=135:
            continue
        for x in row["poses"]:
            if x["oracle_margin"] is None or x["oracle_margin"]<MARGIN:
                c["outside"]+=1
                c["outside_sparse_light"]+=x["sparse"] is True
            elif x["raw"]["light"] is not True:
                c["inside_estimate_not_light"]+=1
            elif x["sparse"] is True:
                c["inside_sparse_light"]+=1
            else:
                c["inside_sparse_abstain"]+=1
    return c


def analyze(rows,probe,split):
    if [tuple(x["args"]) for x in rows]!=jobs(split):
        raise ValueError("wrong cohort")
    xy=np.array([x["center"] for x in probe])
    if any(prior.sq.center(prior.codec.decode(x["frame"])).tolist()!=x["center"] for x in probe):
        raise ValueError("probe data drift")
    # Cache only upstream physical contact integrals, never expose to sparse policy.
    loads=[np.array([np.mean(prior.integrate(x["contacts"],pose)) for x in probe]) for pose in POSES]
    devices={str(k):[device(xy,w,k) for w in loads] for k in SEEDS[split]}
    cases=[evaluate(x,devices[str(x["args"][4])]) for x in rows]
    totals={m:summarize(cases,m) for m in MODES}
    calib={m:sum((d[m] is None if m=="full" else d[m]["bound"] is None) for ds in devices.values() for d in ds) for m in MODES}
    reads={m:[d[m]["reads"] for ds in devices.values() for d in ds] for m in MODES[1:]}
    faults=sum(d["fault"]["fault_seen"] for ds in devices.values() for d in ds)
    physics={name:sum(bool(x.get("outcome",{}).get(name)) for x in rows) for name in ("strict","collision","high","released","alarm")}
    passed=(physics["strict"]==len(rows) and physics["collision"]==0 and physics["high"]==0
            and all(totals[m]["heavy_as_light"]==totals[m]["leaked_partial"]==totals[m]["outside_margin_light"]==0 for m in ("sparse","fault"))
            and totals["sparse"]["light"]>=max(1,totals["full"]["light"]*.5)
            and max(reads["sparse"])<=MAX_READS and totals["missing"]["missing"]==len(rows)*len(POSES))
    groups={}
    for s,w,h in OBJECTS[split]:
        subset=[c for c in cases if tuple(c["args"][1:4])==(s,w,h)]
        groups[f"{s}_{w}x{h}"]={**coverage(subset),"full_light":summarize(subset,"full")["light"]}
    return dict(physics=physics,passed=passed,totals=totals,calibration_failures=calib,queries=reads,
                faults_injected=faults,coverage=coverage(cases),by_shape=groups,devices=devices,cases=cases)


def manifest(root):
    files=[Path(__file__),Path(prior.__file__),root/"PROTOCOL.md",root/"probe.xz",root/"smoke.json",
           *sorted((root/"dev").glob("*.xz")),root/"dev/summary.json"]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def check_dev(root):
    if not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    if manifest(root)!=json.loads((root/"frozen.json").read_bytes()):
        raise ValueError("frozen dev inputs changed")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("smoke","collect","verify"))
    p.add_argument("--split",choices=tuple(SEEDS),default="dev")
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--workers",type=int,default=4)
    opt=p.parse_args(); root,split=opt.root,opt.split
    if opt.action=="smoke":
        row=r.sensor.simulate(("dev","box",36,43,9829000,135,1.),parity=True)
        r.write_json(root/"smoke.json",r.smoke_record(row))
        print("control parity",row["parity"])
        return
    if split=="holdout":
        check_dev(root)
    out=root/split
    if opt.action=="collect":
        out.mkdir(exist_ok=False)
        cohort=jobs(split)
        tasks=[(out/f"{i:03}.xz",cohort[i:i+2]) for i in range(0,len(cohort),2)]
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(r.collect_pair,tasks))
    rows=[x for p in sorted(out.glob("[0-9]*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    probe=json.loads(lzma.decompress((root/"probe.xz").read_bytes()))
    result=json.loads(json.dumps(analyze(rows,probe,split),allow_nan=False))
    if opt.action=="verify":
        if result!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        r.write_json(out/"summary.json",result)
        if split=="dev" and result["passed"]:
            r.write_json(root/"frozen.json",manifest(root))
    print(split,result["physics"],result["calibration_failures"],result["passed"],
          {m:{k:v for k,v in x.items() if k!="by_pose"} for m,x in result["totals"].items()},
          {m:[min(z),float(np.median(z)),max(z)] for m,z in result["queries"].items()},result["coverage"])


if __name__=="__main__":
    main()
