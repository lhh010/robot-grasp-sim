"""Alpha.62: stable lift window and time-bounded tactile evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path
from collections import Counter

import mujoco as mj
import numpy as np
from robot_grasp.so101 import rigid_drive as d

a=d.a
ROOT=Path("experiments/tactile_stable_load")
SEEDS={"dev":range(9191000,9191004),"holdout":range(9190100,9190112)}
OBJECTS={"dev":(("box",37,42),("box",49,53),("cylinder",46,50)),
         "holdout":(("box",35,39),("box",45,47),("box",54,57),("cylinder",42,44),("cylinder",51,55))}
SURFACES={"dev":(1.,1.10),"holdout":(1.,1.20)}
MASSES=(135,155)
STREAMS=("delivered","stress","drift","early_contamination","late_contamination","late_missing","ideal")
TIMES=(400,600,800,1000)
RULES=("raw300","inherited300","bounded300","stable_spread","stable_block")
PRIMARY="stable_block"
PRIMARY_MS=1000
MAX_AGE_MS=2100
MAX_MEDIAN_AGE_MS=2700
MAX_VEL=.25
MAX_ACC=1.5
WINDOW_STEPS=300
BLOCK_STEPS=100
MIN_BLOCK=3
LIMIT=.145

def jobs(split):
    return [(split,s,w,h,i,m,mu) for i in SEEDS[split] for s,w,h in OBJECTS[split]
            for m in MASSES for mu in SURFACES[split]]

def contact_support(frame,local,pad_index,up):
    """Force exerted by the pad on the other geom; positive up supports a load."""
    sign=1. if pad_index==0 else -1.
    normal=sign*frame[0]*local[0]
    tangent=sign*(frame[1]*local[1]+frame[2]*local[2])
    return float(local[0]), float(tangent@up), float((normal+tangent)@up)


def observe(m,data,pads):
    """Sum every pad contact, including external or jaw-jaw contact, without identity filters."""
    up=-m.opt.gravity/np.linalg.norm(m.opt.gravity)
    z=np.zeros((2,3))
    for j,c in enumerate(data.contact):
        if c.efc_address<0 or not any(int(g) in pads for g in c.geom):
            continue
        force=np.zeros(6)
        mj.mj_contactForce(m,data,j,force)
        for side,g in enumerate(c.geom):
            if int(g) in pads:
                z[pads[int(g)]]+=contact_support(c.frame.reshape(3,3),force[:3],side,up)
    return z


class Observer(d.Trial):
    surface=1.
    def configure(self,mass,mu):
        if mu!=1.: raise ValueError("unexpected original surface")
        super().configure(mass,self.surface)

    def measure_grip(self,obs,paths,mode):
        self.axial=[]
        r=super().measure_grip(obs,paths,mode)
        r["axial"]=self.axial
        return r

    def execute(self,paths):
        arm=self.arm
        m,data=self.m,self.d
        pads={int(geom):list(arm.fingers).index(int(m.geom_bodyid[geom])) for geom in self.pad}
        if set(pads.values())!={0,1}: raise ValueError("pad mapping")
        if m.opt.integrator!=mj.mjtIntegrator.mjINT_IMPLICITFAST or abs(m.opt.timestep-.002)>1e-12:
            raise ValueError("solve convention changed")
        original=arm.step
        def collect(q,qd,effort):
            n=self.steps+1
            phase=self.phase
            sample=(n-1)%10==0 and phase in ("approach","lower","close","lift")
            time0=float(data.time)
            original(q,qd,effort)
            if sample:
                time1=float(data.time)
                if abs(time1-time0-.002)>1e-10:
                    raise ValueError("step clock")
                # Cached contact wrench, frame, wrist pose all from the time0 solve;
                # integrated joint aperture is known only at time1. No forward pass.
                z=observe(m,data,pads)
                self.axial.append([n,phase,time0,time1,*z.ravel().tolist(),
                                   float(data.xpos[arm.hand,2]),float(arm.opening())*1000])
        arm.step=collect
        try: return super().execute(paths)
        finally: arm.step=original


class Mu110(Observer): surface=1.10
class Mu115(Observer): surface=1.15
class Mu120(Observer): surface=1.20
class Control110(d.Trial):
    def configure(self,mass,mu): super().configure(mass,1.10)
TRIALS={1.:Observer,1.10:Mu110,1.15:Mu115,1.20:Mu120}


def simulate(args,parity=False):
    row=a.simulate(args[:6],TRIALS[args[-1]],("drive95",))
    z=dict(args=args,status=row["decision"]["status"],
           frame_hashes=[d.c.t.f.a.sha(d.c.t.f.a.decode(x)) for x in row["frames"]],
           candidate=row["decision"]["candidate"])
    if not row["results"]: return z
    arm=row["results"]["drive95"]
    z.update(gate=arm["status"],path_hash=arm.get("path_hash"))
    if arm["status"]!="admitted": return z
    r=a.run_of(row,"drive95")
    i=r["intervention"]
    plan=i["planned"]
    d.verify(r,r,"drive95")
    raw=r["axial"]
    trace=[x for x in raw if x[0]<=plan["lift"]]
    assert trace and all(y[0]-x[0]==10 for x,y in zip(trace,trace[1:]))
    assert all(abs(x[3]-x[2]-.002)<1e-10 for x in trace)
    assert [(x[0],x[1]) for x in trace]==[(x[0],x[1]) for x in r["telemetry"]["trace"]
               if x[0]<=plan["lift"] and x[1] in ("approach","lower","close","lift")]
    first=(r["first"] or {}).get("step")
    z.update(trace=trace,lower=plan["lower"],close=plan["close"],lift=plan["lift"],complete=r["telemetry"]["trace"][-1][0],
             abort=(i["abort"] or {}).get("step"),
             early_open=plan["close"]+first if first is not None else None,
             stop_step=plan["lift"] if r["stop"] else None,trajectory=r["trajectory"],
             outcome=a.outcome(r),normal_Ns=r["normal_Ns"],guard=r["guard"]["enabled"],
             mixed=r["mixed"],contacts=r["contacts"],drive100=r["drive100"])
    for key,mu in (("box_finger",args[-1]),("box_desk",1.6)):
        if r["contacts"].get(key,0)>0 and r["mixed"].get(key)!=mu: raise ValueError("surface mismatch")
    if parity:
        control=a.simulate(args[:6],{1.:d.Trial,1.10:Control110}[args[-1]],("drive95",))
        expected=a.run_of(control,"drive95")
        if {k:v for k,v in r.items() if k!="axial"}!=expected:
            raise ValueError("observable changed run")
        z["parity"]=True
    return z




def packets(record,stream):
    _,shape,w,h,seed,_,_=record["args"]
    n=500
    rng=np.random.default_rng([9190+STREAMS.index(stream),w,h,seed,int(shape=="cylinder")])
    keep=rng.random(n)>=.25
    for j in range(n):
        if rng.random()<.04:keep[j:j+int(rng.integers(3,7))]=False
    sig=1. if stream=="delivered" else 2.
    noise=rng.normal(0.,[.012,.012,.04*sig,.04*sig,.02*sig,.02*sig,.25,.15*sig],(n,8))
    noise[:,:2]+=.02
    bias=rng.normal(0.,.025*sig,2)
    rate=np.clip(rng.normal(0.,.015,2),-.03,.03) if stream=="drift" else np.zeros(2)
    if stream=="ideal":
        keep[:]=True;noise[:]=0.;bias[:]=0.;rate[:]=0.
    trace=record["trace"]
    if len(trace)>n:raise ValueError("grid too long")
    out=[]
    for j,x in enumerate(trace):
        step,phase=x[:2]
        late=record["lower"]-500<step<=record["lower"]
        if not keep[j] or (stream=="late_missing" and late):continue
        error=noise[j,2:4]+bias+step*.002*rate
        normal=np.maximum(0.,np.array([x[4],x[7]])+noise[j,:2])
        tangent=np.array([x[5],x[8]])+error
        total=np.array([x[6],x[9]])+error+noise[j,4:6]
        if ((stream=="early_contamination" and step<=400) or
            (stream=="late_contamination" and late)):
            # Synthetic visible load contamination, not true object/desk contact.
            normal[0]+=.25;tangent[0]+=.12;total[0]+=.12
        acc=None;vel=None
        if j>=1:vel=(x[10]-trace[j-1][10])/.02
        if j>=2:acc=(x[10]-2*trace[j-1][10]+trace[j-2][10])/.02**2+noise[j,7]
        out.append(dict(step=step,arrival=step+21,phase=phase,normal=normal.tolist(),
                       tangent=tangent.tolist(),total=total.tolist(),acc=acc,vel=vel))
    return out


def reference(packets,*,start,end,phase,minimum,first_latest=None):
    usable=[p for p in packets if start<p["step"]<=end and p["arrival"]<=end+21]
    n=len(usable)
    def invalid(reason):return dict(valid=False,reason=reason,n=n)
    if n<minimum or usable[-1]["step"]<end-50 or (first_latest is not None and usable[0]["step"]>first_latest):
        return invalid("missing")
    if any(p["phase"]!=phase for p in usable):return invalid("phase")
    if max(max(p["normal"]) for p in usable)>.12 or max(max(abs(v) for v in p["tangent"]) for p in usable)>.35:
        return invalid("load")
    values=np.array([p["total"] for p in usable]);sums=values.sum(1)
    if np.ptp(np.quantile(sums,[.25,.75]))>.30:return invalid("spread")
    return dict(valid=True,reason="valid",n=n,first=usable[0]["step"],last=usable[-1]["step"],
                middle=float(np.median([p["step"] for p in usable])),
                total_bias=np.median(values,axis=0).tolist(),
                se_N=float(1.4826*np.median(abs(sums-np.median(sums)))/np.sqrt(n)))


def late_reference(p,record,deadline,cap,median_cap=None):
    ref=reference(p,start=record["lower"]-500,end=record["lower"],phase="lower",
                  minimum=16,first_latest=record["lower"]-350)
    if ref["valid"]:
        ref["last_age_ms"]=2*(deadline-ref["last"])
        ref["median_age_ms"]=2*(deadline-ref["middle"])
        if ref["last_age_ms"]>cap or (median_cap is not None and ref["median_age_ms"]>median_cap):
            ref.update(valid=False,reason="age")
    return ref

def masses(rows,ref=None):
    bias=np.zeros(2) if ref is None else np.array(ref["total_bias"])
    return np.array([float(np.sum(p["total"])-np.sum(bias))/max(2.,9.81+p["acc"])
                     for p in rows])

def spread_score(rows,ref=None):
    values=masses(rows,ref)
    q1,med,q3=np.quantile(values,[.25,.5,.75])
    allowance=0. if ref is None else 2*ref["se_N"]/9.81
    return dict(center=float(med),uncertainty=float(.5*(q3-q1)),
                reference_allowance=float(allowance),upper=float(med+.5*(q3-q1)+allowance))

def block_score(groups,ref):
    # Central-estimate uncertainty proxy, not a calibrated confidence bound.
    medians=np.array([np.median(masses(group,ref)) for group in groups])
    center=float(np.mean(medians))
    uncertainty=float(2*np.std(medians,ddof=1)/np.sqrt(len(medians)))
    allowance=float(2*ref["se_N"]/9.81)
    return dict(center=center,uncertainty=uncertainty,reference_allowance=allowance,
                upper=center+uncertainty+allowance,block_medians=medians.tolist())

def evaluate_row(record,stream,ms):
    result=dict(args=record["args"],scores={k:None for k in RULES},
                reasons={k:"admission" for k in RULES},reference={},n300=0,n_stable=0,blocks=[])
    if record.get("gate")!="admitted":return result
    p=packets(record,stream)
    deadline=record["close"]+ms//2
    cutoff=min([record["complete"],record["lift"]]+
               [record[x] for x in ("abort","early_open","stop_step") if record[x] is not None])
    ref0=late_reference(p,record,deadline,1500)
    ref1=late_reference(p,record,deadline,MAX_AGE_MS,MAX_MEDIAN_AGE_MS)
    result.update(reference=dict(inherited=ref0,bounded=ref1),deadline=deadline,cutoff=cutoff,
                  remaining_ms=2*(cutoff-deadline))
    if deadline>=cutoff:
        result["reasons"]={k:"cutoff" for k in RULES}
        return result
    available=[r for r in p if r["arrival"]<=deadline+1 and r["acc"] is not None]
    short=[r for r in available if r["step"]>deadline-150 and r["phase"] in ("close","lift")]
    result["n300"]=len(short)
    stable=[r for r in available if r["step"]>deadline-WINDOW_STEPS and r["phase"]=="lift"
            and r["vel"] is not None and abs(r["acc"])<=MAX_ACC and abs(r["vel"])<=MAX_VEL]
    groups=[[r for r in stable if deadline-WINDOW_STEPS+i*BLOCK_STEPS<r["step"]
             <=deadline-WINDOW_STEPS+(i+1)*BLOCK_STEPS] for i in range(3)]
    result.update(n_stable=len(stable),blocks=[len(g) for g in groups],
                  latest_arrival=max((r["arrival"] for r in stable),default=None))
    for k,ref in (("raw300",None),("inherited300",ref0),("bounded300",ref1)):
        if ref is not None and not ref["valid"]:
            result["reasons"][k]="reference_"+ref["reason"]
        elif len(short)<3:result["reasons"][k]="short_packets"
        else:result["scores"][k]=spread_score(short,ref);result["reasons"][k]="scored"
    for k in ("stable_spread",PRIMARY):
        if not ref1["valid"]:result["reasons"][k]="reference_"+ref1["reason"]
        elif not stable:result["reasons"][k]="no_stable"
        elif min(map(len,groups))<MIN_BLOCK:result["reasons"][k]="stable_blocks"
        else:
            result["scores"][k]=spread_score(stable,ref1) if k=="stable_spread" else block_score(groups,ref1)
            result["reasons"][k]="scored"
    return result

def count(rows,kind):
    values=[None if r["scores"][kind] is None else r["scores"][kind]["upper"]<=LIMIT for r in rows]
    return dict(n=len(rows),light=sum(r["args"][5]==135 for r in rows),
       light_coverage=sum(v is True and r["args"][5]==135 for v,r in zip(values,rows)),
       heavy_as_light=sum(v is True and r["args"][5]==155 for v,r in zip(values,rows)),
       abstention=sum(v is None for v in values),
       reasons=dict(Counter(r["reasons"][kind] if v is None else "light" if v else "score_high"
                            for v,r in zip(values,rows))))

def summarize(rows):
    physical=[r for r in rows if r.get("gate")=="admitted"]
    result=dict(physical=dict(n=len(rows),admitted=len(physical),
        **{k:sum(r["outcome"][k] for r in physical) for k in ("strict","collision","high","released","alarm","stop")}))
    for ms in TIMES:
        table={}
        for stream in STREAMS:
            p=[evaluate_row(r,stream,ms) for r in rows]
            metrics=lambda group:{k:count(group,k) for k in RULES}
            table[stream]=dict(cases=p,total=metrics(p),surface={str(mu):metrics(
                [r for r in p if r["args"][-1]==mu]) for mu in sorted({r["args"][-1] for r in p})})
        result[str(ms)]=table
    return result

def gate(summary):
    table=summary[str(PRIMARY_MS)]
    valid=True;improved=False
    for s in ("delivered","stress","drift"):
        z=table[s]["total"][PRIMARY];raw=summary["400"][s]["total"]["raw300"]
        minimum=(z["light"]+1)//2 if s!="drift" else (z["light"]+3)//4
        valid &= z["heavy_as_light"]==0 and z["light_coverage"]>=minimum
        improved |= (z["heavy_as_light"]<raw["heavy_as_light"] or z["light_coverage"]>raw["light_coverage"])
    for s in ("late_contamination","late_missing"):
        z=table[s]["total"][PRIMARY]
        valid &= z["abstention"]==z["n"] and all(
            r["reference"].get("bounded",{}).get("valid") is False for r in table[s]["cases"])
    return [PRIMARY] if valid and improved else []

def dump(path,z):
    path.write_text(json.dumps(z,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")


def collect(task):
    path,args=task
    rows=[simulate(x) for x in args]
    path.write_bytes(lzma.compress(d.c.t.d.c.canonical(rows),preset=3))
    print(path.name,len(rows),flush=True)


def load(split,root):
    rows=[r for p in sorted((root/split).glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    if [tuple(r["args"]) for r in rows]!=jobs(split):raise ValueError("cohort mismatch")
    for x,y in zip(rows[::2],rows[1::2]):
        assert x["args"][:-1]==y["args"][:-1]
        assert all(x.get(k)==y.get(k) for k in ("status","frame_hashes","candidate","gate","path_hash"))
    return rows


def compact(split,root):
    rows=load(split,root);dest=root/split;tmp=dest/"packed";tmp.mkdir(exist_ok=False)
    for i,seed in enumerate(SEEDS[split]):
        group=[r for r in rows if r["args"][4]==seed]
        (tmp/f"{i:03}.xz").write_bytes(lzma.compress(d.c.t.d.c.canonical(group),preset=3))
    again=[r for p in sorted(tmp.glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    if rows!=again:raise ValueError("packing changed data")
    for p in dest.glob("*.xz"):p.unlink()
    for p in tmp.glob("*.xz"):p.replace(dest/p.name)
    tmp.rmdir()
    if load(split,root)!=rows:raise ValueError("packing changed cohort")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("smoke","collect","compact","freeze","evaluate","verify"))
    p.add_argument("--split",choices=tuple(SEEDS))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--root",type=Path,default=ROOT)
    o=p.parse_args();root=o.root;root.mkdir(parents=True,exist_ok=True)
    if o.action=="smoke":
        row=simulate(("smoke","box",38,43,9199000,135,1.),True)
        if not row.get("parity"):raise ValueError("missing parity")
        dump(root/"smoke.json",dict(args=row["args"],trajectory=row["trajectory"],outcome=row["outcome"],parity=True,
             clocks={k:row[k] for k in ("lower","close","lift","complete")},
             trace_phase_bounds={p:[min(x[0] for x in row["trace"] if x[1]==p),max(x[0] for x in row["trace"] if x[1]==p)] for p in ("approach","lower","close","lift")},
             observations={str(ms):{s:evaluate_row(row,s,ms) for s in STREAMS} for ms in TIMES}))
    elif o.action=="collect":
        split=o.split
        if split is None:p.error("split required")
        if split=="holdout" and not json.loads((root/"selection.json").read_bytes())["gate"]:
            raise ValueError("development gate did not pass")
        dest=root/split;dest.mkdir(exist_ok=True)
        args=jobs(split)
        tasks=[(dest/f"{i:03}.xz",args[i:i+4]) for i in range(0,len(args),4)]
        if any(path.exists() for path,_ in tasks):raise ValueError("refusing overwrite")
        with ProcessPoolExecutor(o.workers) as pool:list(pool.map(collect,tasks))
        load(split,root)
    elif o.action=="compact":compact(o.split,root)
    elif o.action in ("freeze","verify"):
        summary=summarize(load("dev",root));frozen=dict(gate=gate(summary),limit_kg=LIMIT,primary=PRIMARY,primary_ms=PRIMARY_MS)
        if o.action=="freeze":
            dump(root/"dev"/"summary.json",summary);dump(root/"selection.json",frozen)
            print("gate",frozen["gate"],flush=True)
        else:
            assert json.loads((root/"dev"/"summary.json").read_bytes())==summary
            assert json.loads((root/"selection.json").read_bytes())==frozen
            if (root/"holdout"/"summary.json").exists():
                assert json.loads((root/"holdout"/"summary.json").read_bytes())==summarize(load("holdout",root))
            print("exact replay",frozen["gate"],flush=True)
    else:
        frozen=json.loads((root/"selection.json").read_bytes())
        if not frozen["gate"]:raise ValueError("holdout not authorized")
        dump(root/"holdout"/"summary.json",summarize(load("holdout",root)))


if __name__=="__main__":main()
