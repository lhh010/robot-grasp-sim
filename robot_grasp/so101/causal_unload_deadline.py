"""Causal deadline audit of tabletop micro-lift, without controller intervention."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import pad_attachment as attached

bench=attached.lift_bench
ROOT=Path("experiments/causal_unload_deadline")
TRAIN=attached.ROOT/"dev"
SEEDS={"dev":range(11001000,11001003),"holdout":range(11002000,11002012)}
ITEMS={"dev":[(34,37,42,2),(39,40,44,5)],
       "holdout":[(33,35,40,2),(35,39,43,3),(37,37,44,4),(41,35,45,5),(43,39,46,6)]}
SHIFTS=(0,20)
STRESSES=("clean","delayed","loss")
DEADLINE=40
LEAD=20


def jobs(split):
    return [(seed,*item,p,k,s) for seed in SEEDS[split] for item in ITEMS[split]
            for p in bench.PADS for k in attached.LIMITS if p or k=="free" for s in SHIFTS]


def configs():
    return [(period,phase,stress) for period in (1,10,20) for phase in range(period) for stress in STRESSES]


def simulate(job):
    base_job,shift=job[:-1],job[-1]
    m=bench.model(base_job[:-1])
    limit=attached.LIMITS[base_job[-1]]
    linked=limit>0
    gap=force_z=0.
    target=m.body("target").id
    pad=m.body("pad").id if base_job[-2] else None
    d=mj.MjData(m)
    ids={m.geom(k).id:i for i,k in enumerate(("table","left","right"))}
    wrench=np.empty(6)
    rows=[]
    for i in range(bench.END+shift):
        lift,_=bench.command(i-shift)
        force=.95*(bench.ramp((i-bench.PRE)/160)-bench.ramp((i-bench.DOWN-shift)/120))
        d.ctrl[0]=lift
        d.qfrc_applied[-3]=.08*9.81
        d.qfrc_applied[-2:]=force if i<bench.DOWN+shift+120 else np.clip(
            -450*d.qpos[-2:]-2*d.qvel[-2:],-.2,.2)
        if pad is not None:
            gap=d.qpos[2]-d.qpos[9]-base_job[3]/2000
            force_z,linked=attached.tension(gap,d.qvel[2]-d.qvel[8],limit,linked)
            d.xfrc_applied[target,2]=-force_z
            d.xfrc_applied[pad,2]=force_z
        mj.mj_step(m,d)
        loads=np.zeros(3)
        for j in range(d.ncon):
            mj.mj_contactForce(m,d,j,wrench)
            for geom in d.contact[j].geom:
                if geom in ids:
                    loads[ids[geom]]+=wrench[0]
        rows.append([*loads,lift,force,*d.qpos,gap,force_z,linked])
    return np.array(rows)


def sensor(trace):
    if trace.ndim!=2 or trace.shape[1] not in (18,25):
        raise ValueError("expected physical archive")
    return trace[:,:3].copy()


def acquisition(signal, onset, cfg, seed):
    if signal.ndim!=2 or signal.shape[1]!=3 or not np.isfinite(signal).all():
        raise ValueError("expected three finite sensor channels")
    period,phase,stress=cfg
    if cfg not in configs():
        raise ValueError("acquisition config")
    times=np.arange(1,len(signal)+1)
    pick=times%period==phase
    ts=times[pick]
    xs=signal[pick].copy()
    if stress=="loss":
        post=np.flatnonzero(ts>onset)
        if len(post):
            keep=np.arange(len(ts))!=post[0]
            ts,xs=ts[keep],xs[keep]
    if stress!="clean":
        # Noise/jitter injected outside the detector; paired conditions use same seed.
        rng=np.random.default_rng([*seed,period,phase,0 if stress=="delayed" else 1])
        xs+=rng.normal(0.,[.0005*9.81,.01,.01],size=xs.shape)
        delay=(5 if stress=="delayed" else 10)+rng.integers(0,5,len(ts))
    else:
        delay=np.zeros(len(ts),dtype=int)
    xs[:,0]=np.rint(xs[:,0]*1000/9.81*2)*.5*9.81/1000
    xs[:,1:]=np.rint(xs[:,1:]*100)*.01
    return ts,ts+delay,xs


def feature(packets,onset):
    ts,arr,x=packets
    if x.shape!=(len(ts),3) or ts.shape!=arr.shape:
        raise ValueError("invalid packet stream shape")
    end=onset+DEADLINE
    arrived=arr<=end
    if not np.any(arrived):
        return None,None
    if np.any(arr[arrived]<ts[arrived]):
        raise ValueError("packet arrived before acquisition")
    # A future corrupt packet cannot invalidate already-arrived evidence.
    if not np.isfinite(x[arrived]).all():
        return None,None
    # Baseline samples from own pre-contact stable load, not hidden reference.
    pre=arrived&(ts>=90)&(ts<=150)
    if pre.sum()<2:
        return None,None
    before=float(np.median(x[pre,0]))
    post=arrived&(ts>onset)
    if before<.07*9.81 or not np.any(post):
        return None,None
    ratio=[]
    for off in (10,20,30,40):
        available=(arr<=onset+off)&(ts>=90)
        if not available.any():
            return None,None
        idx=np.flatnonzero(available)[np.argmax(ts[available])]
        ratio.append(x[idx,0]/before)
    # Current information at fixed decision time, not interpolated future packets.
    postval=x[post,0]/before
    age=int(end-ts[post].max())
    return np.array([*ratio,np.min(postval),np.mean(postval)]),age


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-50,50)))


def train_model(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or x.shape[1]!=6 or y.shape!=(len(x),) or set(y)!={0,1}:
        raise ValueError("training shape")
    w=np.where(y==1,.5/np.sum(y==1),.5/np.sum(y==0))
    mean=np.sum(x*w[:,None],axis=0)
    scale=np.maximum(np.sqrt(np.sum((x-mean)**2*w[:,None],axis=0)),.01)
    z=np.column_stack([np.ones(len(x)),(x-mean)/scale])
    coeff=np.zeros(z.shape[1])
    lam=.1
    step=1/(.25*np.linalg.norm((z.T*w)@z,ord=2)+lam)
    for _ in range(400):
        grad=z.T@(w*(sigmoid(z@coeff)-y))
        grad[1:]+=lam*coeff[1:]
        coeff-=step*grad
    # Hand statistic threshold determined on same training stream only.
    vals=np.unique(x[:,3])
    thresholds=np.r_[vals[0]-1.,(vals[:-1]+vals[1:])/2,vals[-1]+1.]
    scores=[]
    for direction in (-1,1):
        for t in thresholds:
            pred=direction*(x[:,3]-t)>=0
            scores.append((float(np.sum(w*(pred!=y))),int(direction),float(t)))
    loss,direction,threshold=min(scores)
    return dict(mean=mean.tolist(),scale=scale.tolist(),coeff=coeff.tolist(),
                hand=dict(direction=direction,threshold=threshold,weighted_error=loss))


def decide(packets,onset,model):
    f,age=feature(packets,onset)
    if f is None:
        return dict(hand=None,learned=None,risk=None,age=None)
    h=model["hand"]
    risk=float(sigmoid(np.r_[1.,(f-np.array(model["mean"]))/np.array(model["scale"])]@np.array(model["coeff"])))
    return dict(hand=bool(h["direction"]*(f[3]-h["threshold"])>=0),
                learned=bool(risk>=.5),risk=risk,age=age)


def read_training():
    rows=[attached.load(p) for p in sorted(TRAIN.glob("*.xz"))]
    if [tuple(j) for j,_ in rows]!=attached.jobs("dev"):
        raise ValueError("training cohort drift")
    return rows


def training_inputs(rows):
    x,y=[],[]
    for job,trace in rows:
        if job[-2] and job[-1]!="strong":
            continue
        co=attached.evaluate(job,trace)["co_lift"]
        if co!=(job[-1]=="strong"):
            raise ValueError("training label drift")
        for cfg in configs():
            f,_=feature(acquisition(sensor(trace),bench.CLOSE,cfg,job[:5]),bench.CLOSE)
            if f is not None:
                x.append(f)
                y.append(int(co))
    return np.array(x),np.array(y)


def dump(path,data):
    path.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8")


def hashes(root):
    ps=[Path(__file__),Path(attached.__file__),Path(bench.__file__),root/"PROTOCOL.md",
        root/"model.json",root/"smoke.json",*sorted(TRAIN.glob("*.xz"))]
    if len({p.name for p in ps})!=len(ps):
        raise ValueError("duplicate manifest name")
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ps}


def smoke():
    j=(11009000,36,38,41,2,6,"strong")
    a=attached.simulate(j)
    b=simulate((*j,0))
    c=simulate((*j,20))
    return dict(job=list(j),zero_shift_equal=bool(np.array_equal(a,b)),
                shift_shape=list(c.shape),passed=bool(np.array_equal(a,b) and len(c)==bench.END+20))


def train(root):
    if (root/"model.json").exists():
        raise ValueError("model already frozen")
    r=smoke()
    dump(root/"smoke.json",r)
    if not r["passed"]:
        raise ValueError("smoke parity failure")
    x,y=training_inputs(read_training())
    model=train_model(x,y)
    model["training_count"]=len(x)
    dump(root/"model.json",model)
    dump(root/"freeze.json",hashes(root))


def frozen(root):
    if hashes(root)!=json.loads((root/"freeze.json").read_bytes()):
        raise ValueError("frozen inputs changed")
    return json.loads((root/"model.json").read_bytes())


def archive(path,rows):
    with lzma.open(path,"xb",preset=6) as f:
        f.write(json.dumps([[list(j),list(z.shape)] for j,z in rows]).encode()+b"\n")
        for _,z in rows:
            f.write(z.astype("<f8").tobytes())


def read_archive(path):
    head,raw=lzma.decompress(path.read_bytes()).split(b"\n",1)
    off=0
    rows=[]
    for j,shape in json.loads(head):
        n=int(np.prod(shape))*8
        rows.append((j,np.frombuffer(raw[off:off+n],dtype="<f8").reshape(shape)))
        off+=n
    if off!=len(raw):
        raise ValueError("archive length")
    return rows


def collect(root,split):
    p=root/split
    p.mkdir()
    for seed in SEEDS[split]:
        archive(p/f"{seed}.xz",[(j,simulate(j)) for j in jobs(split) if j[0]==seed])


def truth(job,z):
    shift=job[-1]
    if len(z)!=bench.END+shift or not np.isfinite(z).all():
        raise ValueError("physical trace shape")
    start=z[bench.PRE-1,5:8]
    high=float((z[bench.PAUSE+shift-1,7]-start[2])*1000)
    pad_shift=z[:,14]-z[bench.PRE-1,14] if job[-3] else np.zeros(len(z))
    crossing=np.flatnonzero(pad_shift>.0005)
    pad=float(np.max(pad_shift)*1000)
    final=z[-1,:-3]
    shift_mm=float(np.linalg.norm(final[5:8]-start)*1000)
    tilt=float(np.degrees(np.arccos(np.clip(1-2*(final[9]**2+final[10]**2),-1,1))))
    peak=float(z[:,1:3].max())
    released=bool(np.max(z[-50:,1:3])<.001 and np.max(final[-2:])<.0004)
    physical=bool(1.5<=high<=4 and pad<=.5 and shift_mm<=1 and tilt<=2 and peak<=1.5 and released)
    return dict(cross=None if not len(crossing) else int(crossing[0]+1),pad_mm=pad,
                high_mm=high,shift_mm=shift_mm,peak_N=peak,physical=physical,released=released)


def eval_row(job,z,model):
    t=truth(job,z)
    onset=bench.CLOSE+job[-1]
    signal=sensor(z)
    observations=[]
    for cfg in configs():
        d=decide(acquisition(signal,onset,cfg,job[:5]),onset,model)
        observations.append(dict(config=list(cfg),**d))
    return dict(job=list(job),onset=onset,deadline=onset+DEADLINE,truth=t,observations=observations)


def audit(cases,subset=None):
    ids=[i for i,c in enumerate(configs()) if subset is None or subset(c)]
    out={}
    for mode in ("hand","learned"):
        total=dict(crossings=0,timely=0,missed=0,late=0,unknown_cross=0,bare=0,bare_quiet=0,
                   bare_alarm=0,bare_unknown=0,other=0,other_alarm=0,other_unknown=0,
                   all_phase_cross=0,all_phase_timely=0,min_lead=None,max_age=None)
        for c in cases:
            cross=c["truth"]["cross"]
            if cross is not None:
                total["all_phase_cross"]+=1
            all_ok=True
            for i in ids:
                r=c["observations"][i]
                a=r[mode]
                if r["age"] is not None:
                    total["max_age"]=r["age"] if total["max_age"] is None else max(total["max_age"],r["age"])
                if cross is not None:
                    total["crossings"]+=1
                    if a is None:
                        total["unknown_cross"]+=1
                        total["missed"]+=1
                        all_ok=False
                    elif a:
                        lead=cross-c["deadline"]
                        total["min_lead"]=lead if total["min_lead"] is None else min(total["min_lead"],lead)
                        if lead>=LEAD:
                            total["timely"]+=1
                        else:
                            total["late"]+=1
                            all_ok=False
                    else:
                        total["missed"]+=1
                        all_ok=False
                elif c["job"][-3]==0:
                    total["bare"]+=1
                    total["bare_unknown" if a is None else "bare_alarm" if a else "bare_quiet"]+=1
                else:
                    total["other"]+=1
                    total["other_unknown" if a is None else "other_alarm" if a else "other"]+=1 if a is None or a else 0
            if cross is not None:
                total["all_phase_timely"]+=int(all_ok)
        out[mode]=total
    return out


def analyze(rows,split,model):
    if [tuple(j) for j,_ in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases=[eval_row(j,z,model) for j,z in rows]
    total=audit(cases)
    strata={str((p,s)):audit(cases,lambda c,p=p,s=s:c[0]==p and c[2]==s)
            for p in (1,10,20) for s in STRESSES}
    shifts={str(s):audit([c for c in cases if c["job"][-1]==s]) for s in SHIFTS}
    per_config={str(cfg):audit(cases,lambda c,cfg=cfg:c==cfg) for cfg in configs()}
    a,b=total["learned"],total["hand"]
    gate=dict(all_timely=a["crossings"]>0 and a["timely"]==a["crossings"],
              bare_coverage=all(v["learned"]["bare_quiet"]>=.75*v["learned"]["bare"] for v in per_config.values()),
              improvement=a["timely"]>b["timely"],
              direct_physical=all(c["truth"]["physical"] for c in cases if c["job"][-3]==0))
    return dict(cases=cases,total=total,strata=strata,shifts=shifts,per_config=per_config,
                physical=sum(c["truth"]["physical"] for c in cases),gate=gate,passed=all(gate.values()))


def hold_guard(root):
    frozen(root)
    if not json.loads(lzma.decompress((root/"dev/summary.json.xz").read_bytes()))["passed"]:
        raise ValueError("development gate failed")
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/"dev").glob("*"))}
    if files!=json.loads((root/"held_freeze.json").read_bytes()):
        raise ValueError("development hash mismatch")


def run(root,split,do_collect):
    model=frozen(root)
    if split=="holdout":
        hold_guard(root)
    if do_collect:
        collect(root,split)
    folder=root/split
    rows=[r for p in sorted(folder.glob("*.xz")) if p.name!="summary.json.xz" for r in read_archive(p)]
    result=analyze(rows,split,model)
    encoded=json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    p=folder/"summary.json.xz"
    if do_collect:
        p.write_bytes(lzma.compress(encoded))
        if split=="dev" and result["passed"]:
            dump(root/"held_freeze.json",{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*"))})
    elif lzma.decompress(p.read_bytes())!=encoded:
        raise ValueError("replay mismatch")
    print(split,result["total"],result["physical"],result["gate"])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("train","collect","verify"))
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--split",choices=SEEDS,default="dev")
    a=p.parse_args()
    if a.action=="train":
        train(a.root)
    else:
        run(a.root,a.split,a.action=="collect")


if __name__=="__main__":
    main()
