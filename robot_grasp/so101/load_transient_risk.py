"""Offline three-channel load-transient classification; no controller integration."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import pad_attachment as attached

bench = attached.lift_bench
ROOT = Path("experiments/load_transient_risk")
TRAIN = attached.ROOT/"dev"
STREAMS = ("nominal", "noise", "100hz", "50hz", "false_empty", "combined")
SEEDS = {"dev": range(10901000,10901004), "holdout": range(10902000,10902012)}
ITEMS = {"dev": [(35,39,42,2),(39,37,44,4),(41,35,45,6)],
         "holdout": [(33,35,40,2),(37,39,43,3),(39,35,44,4),(41,39,46,5),(43,37,45,6)]}
PREFIX = bench.PAUSE
LAMBDA = .20
THRESHOLD = .5


def jobs(split):
    return [(seed,*item,p,k) for seed in SEEDS[split] for item in ITEMS[split]
            for p in bench.PADS for k in attached.LIMITS if p or k=="free"]


def prefix(trace):
    if trace.ndim!=2 or trace.shape[0]!=bench.END or trace.shape[1] not in (18,25):
        raise ValueError("trace shape")
    return trace[:PREFIX,:3].copy()


def check_signal(signal):
    return isinstance(signal,np.ndarray) and signal.shape==(PREFIX,3) and np.isfinite(signal).all()


def observed(signal, stream, noise_seed):
    """Acquisition simulator only. Feature extraction never receives noise_seed."""
    if stream not in STREAMS or not check_signal(signal):
        raise ValueError("invalid stream")
    x=signal.copy()
    if stream in ("false_empty","combined"):
        mask=(np.arange(PREFIX)>=bench.UP)&(x[:,0]<.015*9.81)
        x[mask,0]=0.
    if stream in ("noise","combined"):
        rng=np.random.default_rng(noise_seed)
        x+=rng.normal(0.,[.0005*9.81,.01,.01],size=x.shape)
    if stream in ("100hz","50hz","combined"):
        step=10 if stream=="100hz" else 20
        x=x[(np.arange(PREFIX)//step)*step]
    x[:,0]=np.rint(x[:,0]*1000/9.81*2)*.5*9.81/1000
    x[:,1:]=np.rint(x[:,1:]*100)*.01
    return x


def features(signal):
    if not check_signal(signal):
        raise ValueError("expected finite causal three-channel prefix")
    before=float(np.median(signal[90:150,0]))
    if before<.07*9.81:
        raise ValueError("initial load invalid")
    values=[]
    for start in range(400,PREFIX,25):
        block=signal[start:min(start+25,PREFIX)]
        values.extend([np.median(block[:,0])/before,np.median(block[:,1:3].mean(axis=1)),
                       np.median(np.abs(block[:,1]-block[:,2]))])
    return np.asarray(values,dtype=float)


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-50,50)))


def fit(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or x.shape[1]!=42 or y.shape!=(len(x),) or set(y)!={0,1}:
        raise ValueError("training shape/class")
    weights=np.where(y==1,.5/np.sum(y==1),.5/np.sum(y==0))
    mean=np.sum(x*weights[:,None],axis=0)
    scale=np.maximum(np.sqrt(np.sum((x-mean)**2*weights[:,None],axis=0)),np.tile([.01,.02,.02],14))
    z=np.column_stack([np.ones(len(x)),(x-mean)/scale])
    coeff=np.zeros(z.shape[1])
    # 1/4 weighted Gram spectral bound for logistic Hessian, plus L2.
    step=1/(.25*np.linalg.norm((z.T*weights)@z,ord=2)+LAMBDA)
    for _ in range(400):
        grad=z.T@(weights*(sigmoid(z@coeff)-y))
        grad[1:]+=LAMBDA*coeff[1:]
        coeff-=step*grad
    return dict(mean=mean.tolist(),scale=scale.tolist(),coeff=coeff.tolist())


def predict(signal,model):
    try:
        x=features(signal)
    except ValueError:
        return None
    z=np.r_[1.,(x-np.array(model["mean"]))/np.array(model["scale"])]
    return float(sigmoid(z@np.array(model["coeff"])))


def residual(signal):
    if not check_signal(signal):
        return dict(valid=False,admit=False,residual=None)
    # bench.decision uses only PRE and PAUSE windows; no later samples supplied.
    padded=np.concatenate([signal, np.repeat(signal[-1:],bench.END-PREFIX,axis=0)])
    return bench.decision(padded,"nominal")


def decide(signal,model):
    old=residual(signal)
    risk=predict(signal,model)
    learned=old["valid"] and risk is not None and risk<THRESHOLD
    return dict(residual=old, risk=risk, learned=bool(learned),
                veto=bool(old["admit"] and learned))


def read_training():
    rows=[attached.load(p) for p in sorted(TRAIN.glob("*.xz"))]
    if [tuple(job) for job,_ in rows]!=attached.jobs("dev"):
        raise ValueError("alpha108 training cohort mismatch")
    return rows


def training_inputs(rows):
    x,y=[],[]
    for job,trace in rows:
        signal=prefix(trace)
        for stream in STREAMS:
            x.append(features(observed(signal,stream,job[:5])))
            y.append(int(job[-2]!=0))
    return np.array(x),np.array(y)


def dump(path, data):
    path.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8")


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(root):
    paths=[Path(__file__),Path(attached.__file__),Path(bench.__file__),root/"PROTOCOL.md",
           root/"model.json",*sorted(TRAIN.glob("*.xz"))]
    if len({p.name for p in paths})!=len(paths):
        raise ValueError("duplicate manifest basename")
    return {p.name:hash_file(p) for p in paths}


def train(root):
    if (root/"model.json").exists():
        raise FileExistsError("frozen model already exists")
    rows=read_training()
    x,y=training_inputs(rows)
    model=fit(x,y)
    dump(root/"model.json",model)
    dump(root/"training_frozen.json",hashes(root))
    return model


def frozen_model(root):
    if hashes(root)!=json.loads((root/"training_frozen.json").read_bytes()):
        raise ValueError("training inputs changed")
    return json.loads((root/"model.json").read_bytes())


def archive(path,rows):
    header=[[list(job),list(trace.shape)] for job,trace in rows]
    with lzma.open(path,"xb",preset=6) as f:
        f.write(json.dumps(header,allow_nan=False).encode()+b"\n")
        for _,trace in rows:
            f.write(trace.astype("<f8").tobytes())


def read_archive(path):
    head,raw=lzma.decompress(path.read_bytes()).split(b"\n",1)
    result=[]
    offset=0
    for job,shape in json.loads(head):
        n=int(np.prod(shape))*8
        result.append((job,np.frombuffer(raw[offset:offset+n],dtype="<f8").reshape(shape)))
        offset+=n
    if offset!=len(raw):
        raise ValueError("archive size mismatch")
    return result


def collect(root,split):
    folder=root/split
    folder.mkdir()
    for seed in SEEDS[split]:
        rows=[(job,attached.simulate(job)) for job in jobs(split) if job[0]==seed]
        archive(folder/f"{seed}.xz",rows)


def evaluate(job,trace,model):
    physical=attached.evaluate(job,trace)
    x=prefix(trace)
    return dict(job=list(job),physical=physical["physical"],co_lift=physical["co_lift"],
                pad_height=physical["pad_height"],shift_mm=physical["shift_mm"],peak_N=physical["peak_N"],
                streams={s:decide(observed(x,s,job[:5]),model) for s in STREAMS})


def stats(cases):
    out={}
    for s in STREAMS:
        modes={}
        for mode in ("residual","learned","veto"):
            def admit(c):
                d=c["streams"][s]
                return d[mode]["admit"] if mode=="residual" else d[mode]
            right=sum(admit(c) and c["job"][-2]==0 for c in cases)
            wrong=sum(admit(c) and c["job"][-2]!=0 for c in cases)
            modes[mode]=dict(correct=right,wrong=wrong,reject=len(cases)-right-wrong,
                             co_lift_admits=sum(admit(c) and c["co_lift"] for c in cases))
        out[s]=modes
    return out


def analyze(rows,split,model):
    if [tuple(j) for j,_ in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases=[evaluate(j,t,model) for j,t in rows]
    bare=sum(c["job"][-2]==0 for c in cases)
    total=stats(cases)
    groups={kind:stats([c for c in cases if c["job"][-1]==kind and c["job"][-2]!=0])
            for kind in attached.LIMITS}
    gate=dict(zero_wrong=all(total[s]["veto"]["wrong"]==0 for s in STREAMS),
              coverage=all(total[s]["veto"]["correct"]>=.75*bare for s in STREAMS),
              nominal_benefit=total["nominal"]["veto"]["wrong"]<total["nominal"]["residual"]["wrong"])
    return dict(cases=cases,total=total,groups=groups,bare=bare,physical=sum(c["physical"] for c in cases),
                co_lift=sum(c["co_lift"] for c in cases),gate=gate,passed=all(gate.values()))


def development_hashes(root):
    return dict(training=hashes(root),dev={p.name:hash_file(p) for p in sorted((root/"dev").glob("*"))})


def guard(root):
    frozen_model(root)
    if not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    if development_hashes(root)!=json.loads((root/"holdout_frozen.json").read_bytes()):
        raise ValueError("development hash mismatch")


def run(root,split,do_collect):
    model=frozen_model(root)
    if split=="holdout":
        guard(root)
    if do_collect:
        collect(root,split)
    folder=root/split
    rows=[r for p in sorted(folder.glob("*.xz")) for r in read_archive(p)]
    result=analyze(rows,split,model)
    if do_collect:
        dump(folder/"summary.json",result)
        if split=="dev" and result["passed"]:
            dump(root/"holdout_frozen.json",development_hashes(root))
    elif json.loads((folder/"summary.json").read_bytes())!=result:
        raise ValueError("replay mismatch")
    print(split,{k:v for k,v in result.items() if k not in ("cases","groups")})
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
