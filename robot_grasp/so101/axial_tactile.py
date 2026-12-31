"""Alpha.59: shadow-only signed tactile support under fixed high drive."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np
from robot_grasp.so101 import rigid_drive as d

a=d.a
ROOT=Path("experiments/axial_tactile")
SEEDS={"train":range(9162000,9162004),"dev":range(9161000,9161004),
       "holdout":range(9160100,9160112)}
OBJECTS={"train":(("box",34,36),("box",41,44),("box",51,53),("cylinder",40,42),("cylinder",50,52)),
         "dev":(("box",38,41),("box",46,48),("cylinder",45,48)),
         "holdout":(("box",35,39),("box",43,45),("box",55,57),("cylinder",42,44),("cylinder",54,56))}
SURFACES={"train":(1.,1.15),"dev":(1.,1.10),"holdout":(1.,1.20)}
MASSES=(135,155)
STREAMS=("ideal","delivered","stress")
TIMES=(200,400)
KINDS={"normal":6,"tangent":10,"motion":14,"compensated":16}
K=15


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


def shell(mass):
    # Opposite, fixed mirrored pads; a known 135/155 g load, no supporting floor.
    xml=f"""<mujoco><option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
    <worldbody>
    <geom name="left" type="box" pos="-.055 0 .3" size=".03 .04 .1" friction="1 .005 .0001"/>
    <geom name="right" type="box" pos=".055 0 .3" size=".03 .04 .1" friction="1 .005 .0001"/>
    <body pos="0 0 .3"><freejoint/><geom name="load" type="box" size=".03 .03 .03" mass="{mass/1000.}" friction="1 .005 .0001"/></body>
    </worldbody></mujoco>"""
    m=mj.MjModel.from_xml_string(xml)
    data=mj.MjData(m)
    for _ in range(1000): mj.mj_step(m,data)
    p=observe(m,data,{m.geom("left").id:0,m.geom("right").id:1})
    weight=mass/1000*9.81
    if not np.all(p[:,1]>0) or abs(p[:,2].sum()-weight)>1e-5:
        raise ValueError("mirrored static sign/weight mismatch")
    return dict(mass_g=mass,weight_N=weight,normal_tangent_total_N=p.tolist(),
                velocity_m_s=data.qvel[:3].tolist(),accel_m_s2=data.qacc[:3].tolist())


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


def packets(record,ms,stream):
    if record.get("gate")!="admitted": return None
    deadline=record["close"]+ms//2
    if (record["complete"]<deadline or record["lift"]<deadline
        or any(record[k] is not None and record[k]<=deadline for k in ("abort","early_open","stop_step"))):
        return None
    _,shape,w,h,seed,_,_=record["args"]
    rng=np.random.default_rng([9160 if stream=="delivered" else 9161,w,h,seed,int(shape=="cylinder")])
    n=500
    if len(record["trace"])>n: raise ValueError("packet grid too long")
    keep=np.ones(n,dtype=bool)
    noise=np.zeros((n,8))
    delay=1
    if stream!="ideal":
        delay=21 # same 40ms extra packet delivery as alpha.58
        keep=rng.random(n)>=.25
        for j in range(n):
            if rng.random()<.04: keep[j:j+int(rng.integers(3,7))]=False
        # Normal, tangential, and total vertical share tangential sensor error.
        # Stress doubles shear/accel errors; same draw identities across masses/surfaces.
        sig=1. if stream=="delivered" else 2.
        noise=rng.normal(0.,[.012,.012,.04*sig,.04*sig,.02*sig,.02*sig,.25,.15*sig],(n,8))
        noise[:,:2]+=.02
        bias=rng.normal(0.,.025*sig,2)
        noise[:,2:4]+=bias
    rows=[]
    dt=.02
    trace=record["trace"]
    for j,x in enumerate(trace):
        step,phase=x[:2]
        if j<2 or step+delay>deadline+1 or step<=deadline-150 or not keep[j] or phase not in ("close","lift"):
            continue
        # Backward differences only, arm kinematics (no object state).
        vel=(x[10]-trace[j-1][10])/dt
        acc=(x[10]-2*trace[j-1][10]+trace[j-2][10])/dt**2+noise[j,7]
        tang=float(x[5]+x[8]+noise[j,2]+noise[j,3])
        total=float(x[6]+x[9]+noise[j,2]+noise[j,3]+noise[j,4]+noise[j,5])
        lo,hi=sorted(np.maximum(0.,[x[4]+noise[j,0],x[7]+noise[j,1]]))
        apparent=total/max(2.,9.81+acc)
        rows.append([x[11]+noise[j,6],lo,hi,tang,total,vel,acc,apparent])
    if len(rows)<3:return None
    q1,med,q3=np.quantile(rows,[.25,.5,.75],axis=0)
    return np.stack([med,q3-q1],axis=1).ravel().tolist()


def fit(rows):
    model={}
    for ms in TIMES:
        r=[(x["args"],packets(x,ms,"delivered")) for x in rows]
        r=[(args,z) for args,z in r if z is not None]
        features=np.array([z for _,z in r])
        if len(r)<K or len({args[5] for args,_ in r})!=2: raise ValueError("insufficient training")
        # Ideal comparator trained separately on ideal signals.
        model[str(ms)]={"delivered":dict(features=features.tolist(),scale=np.maximum(features.std(0),1e-8).tolist(),
            heavy=[args[5]==155 for args,_ in r],args=[args for args,_ in r])}
        ir=[(x["args"],packets(x,ms,"ideal")) for x in rows]
        ir=[(args,z) for args,z in ir if z is not None]
        f=np.array([z for _,z in ir])
        model[str(ms)]["ideal"]=dict(features=f.tolist(),scale=np.maximum(f.std(0),1e-8).tolist(),
            heavy=[args[5]==155 for args,_ in ir],args=[args for args,_ in ir])
    return model


def votes(model,z,kind):
    if z is None:return None
    n=KINDS[kind]
    delta=((np.array(model["features"])[:,:n]-np.array(z)[:n])/np.array(model["scale"])[:n])**2
    ix=np.argsort(delta.sum(1),kind="stable")[:K]
    return int(sum(model["heavy"][i] for i in ix))


def predictions(rows,model,stream,ms):
    m=model[str(ms)]["ideal" if stream=="ideal" else "delivered"]
    out=[]
    for row in rows:
        z=packets(row,ms,stream)
        out.append(dict(args=row["args"],features=z,votes={k:votes(m,z,k) for k in KINDS}))
    return out


def threshold(pred,kind):
    return max(k for k in range(-1,8) if not any(r["args"][5]==155 and r["votes"][kind] is not None
        and r["votes"][kind]<=k for r in pred))


def metrics(pred,kind,k):
    light=[r for r in pred if r["votes"][kind] is not None and r["votes"][kind]<=k]
    heavy=sum(r["args"][5]==155 for r in light)
    return dict(n=len(pred),heavy_as_light=heavy,light_coverage=len(light)-heavy,
                coverage=len(light),missing=sum(r["votes"][kind] is None for r in pred),threshold=k)


def calibrate(rows,model):
    return {str(ms):{stream:{kind:threshold(predictions(rows,model,stream,ms),kind)
            for kind in KINDS} for stream in ("ideal","delivered")} for ms in TIMES}


def summarize(rows,model,cal):
    result={}
    for ms in TIMES:
        r={}
        for stream in STREAMS:
            pred=predictions(rows,model,stream,ms)
            cutoff=cal[str(ms)]["ideal" if stream=="ideal" else "delivered"]
            def scores(group):
                return {k:dict(majority=metrics(group,k,7),conservative=metrics(group,k,cutoff[k])) for k in KINDS}
            r[stream]=dict(cases=pred,total=scores(pred),surface={str(mu):scores([x for x in pred if x["args"][-1]==mu])
                        for mu in sorted({x["args"][-1] for x in pred})})
        result[str(ms)]=r
    physical=[r for r in rows if r.get("gate")=="admitted"]
    result["physical"]=dict(n=len(rows),admitted=len(physical),
        **{k:sum(r["outcome"][k] for r in physical) for k in ("strict","collision","high","released","alarm","stop")})
    return result


def gate(summary):
    # Frozen primary decision at 400 ms: actual delivered and independent stress,
    # zero heavy accepted and strictly more true light accepted than normal-only.
    selected=[]
    for k in ("tangent","motion","compensated"):
        if all((m:=summary["400"][s]["total"][k]["conservative"])["heavy_as_light"]==0
               and m["light_coverage"]>summary["400"][s]["total"]["normal"]["conservative"]["light_coverage"]
               for s in ("delivered","stress")):selected.append(k)
    return selected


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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("smoke","collect","freeze","evaluate"))
    p.add_argument("--split",choices=tuple(SEEDS))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--root",type=Path,default=ROOT)
    opt=p.parse_args()
    root=opt.root
    root.mkdir(parents=True,exist_ok=True)
    if opt.action=="smoke":
        result={"static":[shell(m) for m in MASSES],"parity":[simulate(jobs("dev")[i],True) for i in (0,3)]}
        if not all(r.get("parity") for r in result["parity"]):raise ValueError("missing parity")
        # Compact parity proof: no need to archive duplicate trajectory.
        for r in result["parity"]:r.pop("trace")
        dump(root/"smoke.json",result)
    elif opt.action=="collect":
        split=opt.split
        if split is None: p.error("split required")
        if split=="holdout" and not json.loads((root/"model.json").read_bytes())["gate"]:
            raise ValueError("development gate did not pass")
        dest=root/split
        dest.mkdir(exist_ok=True)
        args=jobs(split)
        tasks=[(dest/f"{i:03}.xz",args[i:i+4]) for i in range(0,len(args),4)]
        if any(path.exists() for path,_ in tasks):raise ValueError("refusing overwrite")
        with ProcessPoolExecutor(opt.workers) as pool:list(pool.map(collect,tasks))
        load(split,root)
    elif opt.action=="freeze":
        tr,dev=(load(s,root) for s in ("train","dev"))
        model=fit(tr)
        cal=calibrate(dev,model)
        summary=summarize(dev,model,cal)
        selected=gate(summary)
        dump(root/"model.json",dict(model=model,calibration=cal,gate=selected))
        dump(root/"dev"/"summary.json",summary)
        print("dev gate",selected,flush=True)
    else:
        frozen=json.loads((root/"model.json").read_bytes())
        if not frozen["gate"]:raise ValueError("holdout not authorized by gate")
        rows=load("holdout",root)
        dump(root/"holdout"/"summary.json",summarize(rows,frozen["model"],frozen["calibration"]))


if __name__=="__main__":main()
