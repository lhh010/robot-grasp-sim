"""Alpha.60: fixed-drive shadow calibration from causal unloaded pad samples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np
from robot_grasp.so101 import rigid_drive as d

a=d.a
ROOT=Path("experiments/tactile_zero")
SEEDS={"train":range(9172000,9172004),"dev":range(9171000,9171004),
       "holdout":range(9170100,9170112)}
OBJECTS={"train":(("box",34,39),("box",40,45),("box",50,55),("cylinder",39,44),("cylinder",49,54)),
         "dev":(("box",37,39),("box",47,49),("cylinder",46,47)),
         "holdout":(("box",35,36),("box",43,47),("box",54,57),("cylinder",41,46),("cylinder",53,55))}
SURFACES={"train":(1.,1.15),"dev":(1.,1.10),"holdout":(1.,1.20)}
MASSES=(135,155)
STREAMS=("delivered","stress","drift","contaminated")
TIMES=(200,400)
K=15
# Alpha.59 measurement subset only, verified prior source e6f5839.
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
    trace=[x for x in raw if x[0]<=plan["close"]+201]
    assert trace and all(y[0]-x[0]==10 for x,y in zip(trace,trace[1:]))
    assert all(abs(x[3]-x[2]-.002)<1e-10 for x in trace)
    assert [(x[0],x[1]) for x in trace]==[(x[0],x[1]) for x in r["telemetry"]["trace"]
               if x[0]<=plan["close"]+201 and x[1] in ("approach","lower","close","lift")]
    first=(r["first"] or {}).get("step")
    z.update(trace=trace,close=plan["close"],lift=plan["lift"],complete=r["telemetry"]["trace"][-1][0],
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



# Fixed calibration and physical score; threshold is not fitted to the evaluation data.
CAL_END=200 # first 400ms of open approach
CAL_DELIVERY=CAL_END+21
LIMIT=.145 # kg, midpoint of the predeclared 135/155g evaluation loads


def observe_packets(record,stream):
    """Same packet clock and synthetic errors for raw and calibrated lanes."""
    _,shape,w,h,seed,_,_=record["args"]
    n=500
    sid={"delivered":9170,"stress":9171,"drift":9172,"contaminated":9173}[stream]
    rng=np.random.default_rng([sid,w,h,seed,int(shape=="cylinder")])
    keep=rng.random(n)>=.25
    for j in range(n):
        if rng.random()<.04:keep[j:j+int(rng.integers(3,7))]=False
    sig=1. if stream=="delivered" else 2.
    noise=rng.normal(0.,[.012,.012,.04*sig,.04*sig,.02*sig,.02*sig,.25,.15*sig],(n,8))
    noise[:,:2]+=.02
    bias=rng.normal(0.,.025*sig,2)
    rate=np.clip(rng.normal(0.,.015,2),-.03,.03) if stream=="drift" else np.zeros(2)
    trace=record["trace"]
    if len(trace)>n:raise ValueError("grid too long")
    out=[]
    for j,x in enumerate(trace):
        if not keep[j]:continue
        step,phase=x[:2]
        elapsed=step*.002
        error=noise[j,2:4]+bias+elapsed*rate
        normal=np.maximum(0.,np.array([x[4],x[7]])+noise[j,:2])
        tangent=np.array([x[5],x[8]])+error
        total=np.array([x[6],x[9]])+error+noise[j,4:6]
        if stream=="contaminated" and step<=CAL_END:
            # Observable sensor contamination injection, not a physical contact experiment.
            normal[0]+=.25;tangent[0]+=.12;total[0]+=.12
        vel=acc=None
        if j>=2:
            vel=(x[10]-trace[j-1][10])/.02
            acc=(x[10]-2*trace[j-1][10]+trace[j-2][10])/.02**2+noise[j,7]
        out.append(dict(step=step,arrival=step+21,phase=phase,normal=normal.tolist(),
            tangent=tangent.tolist(),total=total.tolist(),opening=x[11]+noise[j,6],vel=vel,acc=acc))
    return out


def reference(packets):
    p=[r for r in packets if r["step"]<=CAL_END and r["arrival"]<=CAL_DELIVERY]
    if len(p)<8 or not p or p[-1]["step"]<CAL_END-50:
        return dict(valid=False,reason="missing",n=len(p))
    if any(r["phase"]!="approach" for r in p):
        return dict(valid=False,reason="phase",n=len(p))
    # Fail the whole reference instead of discarding contaminated readings.
    if max(max(r["normal"]) for r in p)>.12 or max(max(abs(x) for x in r["tangent"]) for r in p)>.35:
        return dict(valid=False,reason="load",n=len(p))
    t=np.array([r["tangent"] for r in p])
    z=np.array([r["total"] for r in p])
    sums=z.sum(1)
    med=np.median(sums)
    sigma=1.4826*np.median(abs(sums-med))/np.sqrt(len(sums))
    if np.ptp(np.quantile(sums,[.25,.75]))>.30:
        return dict(valid=False,reason="spread",n=len(p))
    return dict(valid=True,reason="valid",n=len(p),last_source=p[-1]["step"],
                tangent_bias=np.median(t,axis=0).tolist(),total_bias=np.median(z,axis=0).tolist(),
                support_SE_N=float(sigma))


def features(packets,record,ms):
    ref=reference(packets)
    deadline=record["close"]+ms//2
    eligible=record["complete"]>=deadline and record["lift"]>=deadline and all(
        record[k] is None or record[k]>deadline for k in ("abort","early_open","stop_step"))
    rows=[r for r in packets if eligible and r["arrival"]<=deadline+1 and r["step"]>deadline-150
          and r["phase"] in ("close","lift") and r["vel"] is not None]
    if len(rows)<3:
        return dict(reference=ref,raw=None,zeroed=None,raw_upper=None,zeroed_upper=None)
    results={}
    for kind in ("raw","zeroed"):
        if kind=="zeroed" and not ref["valid"]:
            results[kind]=results[kind+"_upper"]=None
            continue
        data=[]
        for p in rows:
            t=sum(p["tangent"]);z=sum(p["total"])
            if kind=="zeroed":
                t-=sum(ref["tangent_bias"])
                z-=sum(ref["total_bias"])
            lo,hi=sorted(p["normal"])
            data.append([p["opening"],lo,hi,t,z,p["vel"],p["acc"],z/max(2.,9.81+p["acc"])])
        q1,med,q3=np.quantile(data,[.25,.5,.75],axis=0)
        f=np.stack([med,q3-q1],axis=1).ravel().tolist()
        results[kind]=f
        allowance=2*ref["support_SE_N"]/9.81 if kind=="zeroed" else 0.
        results[kind+"_upper"]=float(f[14]+.5*f[15]+allowance)
    return dict(reference=ref,**results)


def row_features(row,stream,ms):
    if row.get("gate")!="admitted":
        return dict(reference=dict(valid=False,reason="gate",n=0),raw=None,zeroed=None,raw_upper=None,zeroed_upper=None)
    return features(observe_packets(row,stream),row,ms)


def fit(rows):
    model={}
    for ms in TIMES:
        rr=[(r["args"],row_features(r,"delivered",ms)) for r in rows]
        model[str(ms)]={}
        for kind in ("raw","zeroed"):
            selected=[(args,z[kind]) for args,z in rr if z[kind] is not None]
            if len(selected)<K or len({args[5] for args,_ in selected})!=2:raise ValueError("insufficient training")
            # Use same 16-D compensated representation to isolate calibration.
            z=np.array([v for _,v in selected])
            model[str(ms)][kind]=dict(features=z.tolist(),scale=np.maximum(z.std(0),1e-8).tolist(),
                heavy=[args[5]==155 for args,_ in selected],args=[args for args,_ in selected])
    return model


def vote(model,feature):
    if feature is None:return None
    delta=((np.array(model["features"])-np.array(feature))/np.array(model["scale"]))**2
    ix=np.argsort(delta.sum(1),kind="stable")[:K]
    return int(sum(model["heavy"][i] for i in ix))


def predict(rows,model,stream,ms):
    output=[]
    for row in rows:
        f=row_features(row,stream,ms)
        votes={kind:vote(model[str(ms)][kind],f[kind]) for kind in ("raw","zeroed")}
        output.append(dict(args=row["args"],features=f,votes=votes))
    return output


def calibrate(dev,model):
    thresholds={}
    for ms in TIMES:
        pred=predict(dev,model,"delivered",ms)
        thresholds[str(ms)]={k:max(n for n in range(-1,8) if not any(r["args"][5]==155 and
            r["votes"][k] is not None and r["votes"][k]<=n for r in pred)) for k in ("raw","zeroed")}
    return thresholds


def decision(r,rule,threshold):
    f=r["features"]
    if rule.endswith("_knn"):
        k=rule.split("_")[0]
        score=r["votes"][k]
        return None if score is None else score<=threshold[k]
    k,method=rule.split("_")
    score=f[k+"_upper"] if method=="upper" else (f[k][14] if f[k] is not None else None)
    return None if score is None else score<=LIMIT


RULES=("raw_median","zeroed_median","raw_upper","zeroed_upper","raw_knn","zeroed_knn")


def measure(rows,rule,threshold):
    dec=[decision(r,rule,threshold) for r in rows]
    return dict(n=len(rows),light=sum(r["args"][5]==135 for r in rows),
      heavy_as_light=sum(v is True and r["args"][5]==155 for v,r in zip(dec,rows)),
      light_coverage=sum(v is True and r["args"][5]==135 for v,r in zip(dec,rows)),
      missing=sum(v is None for v in dec))


def summarize(rows,model,cal):
    from collections import Counter
    physical=[r for r in rows if r.get("gate")=="admitted"]
    out=dict(physical=dict(n=len(rows),admitted=len(physical),
        **{k:sum(r["outcome"][k] for r in physical) for k in ("strict","collision","high","released","alarm","stop")}))
    for ms in TIMES:
        table={}
        for stream in STREAMS:
            p=predict(rows,model,stream,ms)
            cut=cal[str(ms)]
            scores=lambda z:{r:measure(z,r,cut) for r in RULES}
            table[stream]=dict(cases=p,total=scores(p),reference_reasons=dict(Counter(
                r["features"]["reference"]["reason"] for r in p)),surface={str(mu):scores(
                [r for r in p if r["args"][-1]==mu]) for mu in sorted({r["args"][-1] for r in p})})
        out[str(ms)]=table
    return out


def gate(dev):
    table=dev["400"]
    improved=False
    for s in ("delivered","stress","drift"):
        z=table[s]["total"]["zeroed_upper"];old=table[s]["total"]["raw_upper"]
        minimum=(z["light"]+1)//2 if s!="drift" else (z["light"]+3)//4
        if z["heavy_as_light"]!=0 or z["light_coverage"]<minimum:return False
        improved|=old["heavy_as_light"]>0 or (z["light_coverage"]>old["light_coverage"])
    return bool(improved and not table["contaminated"]["reference_reasons"].get("valid",0))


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
    rows=load(split,root)
    dest=root/split;temp=dest/"packed"
    temp.mkdir(exist_ok=False)
    for i,seed in enumerate(SEEDS[split]):
        group=[r for r in rows if r["args"][4]==seed]
        (temp/f"{i:03}.xz").write_bytes(lzma.compress(d.c.t.d.c.canonical(group),preset=3))
    new=[r for p in sorted(temp.glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    if new!=rows:raise ValueError("packing mismatch")
    for p in dest.glob("*.xz"):p.unlink()
    for p in temp.glob("*.xz"):p.replace(dest/p.name)
    temp.rmdir()
    if load(split,root)!=rows:raise ValueError("repacking mismatch")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("smoke","collect","compact","freeze","evaluate","verify"))
    p.add_argument("--split",choices=tuple(SEEDS))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--root",type=Path,default=ROOT)
    opt=p.parse_args();root=opt.root;root.mkdir(parents=True,exist_ok=True)
    if opt.action=="smoke":
        r=simulate(jobs("dev")[0],True)
        if not r.get("parity"):raise ValueError("missing parity")
        result=dict(args=r["args"],trajectory=r["trajectory"],outcome=r["outcome"],
                    reference={s:row_features(r,s,400)["reference"] for s in STREAMS},parity=True)
        dump(root/"smoke.json",result)
    elif opt.action=="collect":
        split=opt.split
        if split is None:p.error("split required")
        if split=="holdout" and not json.loads((root/"model.json").read_bytes())["gate"]:
            raise ValueError("development gate did not pass")
        dest=root/split;dest.mkdir(exist_ok=True)
        args=jobs(split)
        tasks=[(dest/f"{i:03}.xz",args[i:i+4]) for i in range(0,len(args),4)]
        if any(path.exists() for path,_ in tasks):raise ValueError("refusing overwrite")
        with ProcessPoolExecutor(opt.workers) as pool:list(pool.map(collect,tasks))
        load(split,root)
    elif opt.action=="compact":
        compact(opt.split,root)
    elif opt.action in ("freeze","verify"):
        tr,dev=(load(s,root) for s in ("train","dev"))
        m=fit(tr);c=calibrate(dev,m);summary=summarize(dev,m,c)
        artifact=dict(model=m,calibration=c,gate=gate(summary))
        if opt.action=="freeze":
            dump(root/"model.json",artifact);dump(root/"dev"/"summary.json",summary)
            print("gate",artifact["gate"],flush=True)
        else:
            assert json.loads((root/"model.json").read_bytes())==artifact
            assert json.loads((root/"dev"/"summary.json").read_bytes())==summary
            if (root/"holdout"/"summary.json").exists():
                hold=load("holdout",root)
                assert json.loads((root/"holdout"/"summary.json").read_bytes())==summarize(hold,m,c)
            print("exact replay",artifact["gate"],flush=True)
    else:
        frozen=json.loads((root/"model.json").read_bytes())
        if not frozen["gate"]:raise ValueError("holdout not authorized")
        rows=load("holdout",root)
        dump(root/"holdout"/"summary.json",summarize(rows,frozen["model"],frozen["calibration"]))


if __name__=="__main__":main()
