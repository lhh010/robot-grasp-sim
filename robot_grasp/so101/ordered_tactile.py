"""Independent causal, shadow-only screening on fixed high-drive trajectories."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import rigid_drive as d, surface_drive as s, tactile_timing as timing

a = d.a
ROOT = Path("experiments/ordered_tactile")
TIMES = timing.TIMES
KINDS = {"summary": 6, "packet": 9, "ordered": 12}
STREAMS = (9150, 9151)
SEEDS = {"train": range(9152000, 9152004), "dev": range(9151000, 9151004),
         "holdout": range(9150100, 9150112)}
OBJECTS = {
    "train": (("box",34,37),("box",40,43),("box",52,54),("cylinder",39,41),("cylinder",49,51)),
    "dev": (("box",37,40),("box",47,50),("cylinder",46,49)),
    "holdout": (("box",35,38),("box",42,45),("box",54,56),("cylinder",41,44),("cylinder",53,56)),
}
SURFACES = {"train": (1.,1.15), "dev": (1.,1.10), "holdout": (1.,1.20)}
MASSES = (135,155)
NEIGHBORS = 15


def jobs(split):
    return [(split, shape, w, h, seed, mass, mu)
            for seed in SEEDS[split] for shape,w,h in OBJECTS[split]
            for mass in MASSES for mu in SURFACES[split]]


class Surface110(d.Trial):
    def configure(self, mass, mu):
        if mu != 1.:
            raise ValueError("unexpected nominal friction")
        super().configure(mass, 1.10)


class Surface120(d.Trial):
    def configure(self, mass, mu):
        if mu != 1.:
            raise ValueError("unexpected nominal friction")
        super().configure(mass, 1.20)


TRIALS = {1.: d.Trial, 1.15: s.RoughTrial, 1.10: Surface110, 1.20: Surface120}


def channel(args, stream):
    """The acquisition-noise seed never depends on mass or friction."""
    _,shape,w,h,seed,_,_ = args
    n = 500
    rng = np.random.default_rng([stream,w,h,seed,0 if shape == "box" else 1])
    normal = rng.normal(0,.012,(n,2))+.02
    gap = rng.normal(0,.25,n)
    keep = rng.random(n) >= .25
    i = 0
    while i < n:
        if rng.random() < .04:
            k = int(rng.integers(3,7))
            keep[i:i+k] = False
            i += k
        else:
            i += 1
    return keep,normal,gap


def extract(trace, deadline, ch):
    keep,noise,gap = ch
    received = []
    for j,(step,phase,left,right,opening) in enumerate(trace):
        if step+21 > deadline+1:
            break
        if phase in ("close","lift") and step > deadline-150 and keep[j]:
            lo,hi = sorted(np.maximum(0., np.array([left,right])+noise[j]))
            received.append((step,opening+gap[j],lo,hi))
    if len(received)<3:
        return None
    z = np.asarray(received, dtype=float)
    q1,med,q3 = np.quantile(z[:,1:],[.25,.50,.75],axis=0)
    summary = np.stack([med,q3-q1],axis=1).ravel()
    times = z[:,0]
    packet = [len(times),2*(deadline+1-(times[-1]+21)),2*np.diff(times).max()]
    k = len(times)//2
    first,last = z[:k],z[k:]
    dt = np.median(last[:,0])-np.median(first[:,0])
    if dt<=0:
        raise ValueError("non-increasing time")
    slope = (np.median(last[:,1:],axis=0)-np.median(first[:,1:],axis=0))*50/dt
    return np.r_[summary,packet,slope].tolist()


def simulate(args):
    row = a.simulate(args[:6], TRIALS[args[-1]], ("drive95",))
    result = dict(args=args,status=row["decision"]["status"],
                  frame_hashes=[d.c.t.f.a.sha(d.c.t.f.a.decode(x)) for x in row["frames"]],
                  candidate=row["decision"]["candidate"])
    if not row["results"]:
        if result["candidate"] is not None:
            raise ValueError("missing run")
        return result
    arm = row["results"]["drive95"]
    result.update(gate=arm["status"],path_hash=arm.get("path_hash"))
    if arm["status"]!="admitted":
        return result
    r = a.run_of(row,"drive95")
    info = r["intervention"]
    plan = info["planned"]
    end = plan["close"] + max(TIMES)//2
    original = r["telemetry"]["trace"]
    # Prefix with original source indices, no desk force/ground truth fields.
    trace = [[x[0],x[1],x[2],x[3],x[5]] for x in original if x[0]<=end+1]
    if not trace or any(y[0]-x[0]!=10 for x,y in zip(trace,trace[1:])):
        raise ValueError("trace grid changed")
    complete = original[-1][0]
    abort = (info["abort"] or {}).get("step")
    d.verify(r,r,"drive95")
    first = (r["first"] or {}).get("step")
    early_open = plan["close"]+first if first is not None else None
    stop_step = plan["lift"] if r["stop"] else None
    for name,wanted in (("box_finger",args[-1]),("box_desk",1.6)):
        if r["contacts"].get(name,0)>0 and r["mixed"].get(name)!=wanted:
            raise ValueError("unexpected contact friction")
    result.update(outcome=a.outcome(r),normal_Ns=r["normal_Ns"],trace=trace,
                  close=plan["close"],lift=plan["lift"],complete=complete,abort=abort,
                  early_open=early_open,stop_step=stop_step,
                  trajectory=r["trajectory"],before=r["before"],drive100=r["drive100"],
                  contacts=r["contacts"],mixed=r["mixed"],guard=r["guard"]["enabled"])
    return result


def observations(record, stream):
    args = record["args"]
    out = {}
    for ms in TIMES:
        features = None
        if record.get("gate")=="admitted":
            deadline = record["close"]+ms//2
            if (record["complete"]>=deadline and record["lift"]>=deadline
                    and all(record[k] is None or record[k]>deadline for k in ("abort","early_open","stop_step"))):
                features=extract(record["trace"],deadline,channel(args,stream))
        out[str(ms)] = features
    return out


def cohort(rows, stream):
    return [dict(args=r["args"],features=observations(r,stream)) for r in rows]


def train(rows):
    data=cohort(rows,STREAMS[0])
    model={}
    for ms in map(str,TIMES):
        used=[r for r in data if r["features"][ms] is not None]
        if len(used)<NEIGHBORS or len({r["args"][5] for r in used})!=2:
            raise ValueError("insufficient training")
        z=np.asarray([r["features"][ms] for r in used])
        model[ms]=dict(rows=z.tolist(),scale=np.maximum(z.std(0),1e-8).tolist(),
                       heavy=[r["args"][5]==155 for r in used],
                       args=[r["args"] for r in used])
    return model


def votes(model, feature, kind):
    if feature is None:
        return None
    n=KINDS[kind]
    x=np.asarray(model["rows"])[:,:n]
    z=((x-np.asarray(feature)[:n])/np.asarray(model["scale"])[:n])**2
    ix=np.argsort(z.sum(1),kind="stable")[:NEIGHBORS]
    return sum(model["heavy"][i] for i in ix)


def predictions(model, data):
    out=[]
    for row in data:
        report={}
        for time,f in row["features"].items():
            report[time]={kind:votes(model[time],f,kind) for kind in KINDS}
        out.append(dict(args=row["args"],features=row["features"],votes=report))
    return out


def calibrate(pred):
    return {str(ms):{kind:max(k for k in range(-1,8)
                  if not any(r["args"][5]==155 and r["votes"][str(ms)][kind] is not None
                             and r["votes"][str(ms)][kind]<=k for r in pred))
                  for kind in KINDS} for ms in TIMES}


def metrics(rows, ms, kind, threshold):
    truth=np.array([r["args"][5]==155 for r in rows],dtype=bool)
    v=[r["votes"][str(ms)][kind] for r in rows]
    light=np.asarray([x is not None and x<=threshold for x in v],dtype=bool)
    return dict(n=len(rows),heavy=int(truth.sum()),light=int((~truth).sum()),
                coverage=int(light.sum()),heavy_as_light=int((light & truth).sum()),
                light_as_heavy=int((~light & ~truth).sum()),correct=int((light!=truth).sum()),
                missing=sum(x is None for x in v))


def compare(rows,ms,new,old,new_k,old_k):
    ids=sorted({r["args"][4] for r in rows})
    rng=np.random.default_rng(915)
    index=rng.integers(len(ids),size=(10000,len(ids)))
    result={}
    for label,which in (("coverage",None),("heavy_as_light",155),("light_coverage",135)):
        pairs=[]
        for r in rows:
            if which is not None and r["args"][5]!=which:
                continue
            n,o=(r["votes"][str(ms)][k] for k in (new,old))
            n=n is not None and n<=new_k
            o=o is not None and o<=old_k
            pairs.append((r["args"],int(n)-int(o)))
        blocks=Counter()
        for args,delta in pairs:
            blocks[args[4]]+=delta
        samples=np.asarray([blocks[k] for k in ids])[index].sum(1)
        result[label]=dict(added=sum(v==1 for _,v in pairs),removed=sum(v==-1 for _,v in pairs),
                           delta=sum(v for _,v in pairs),interval=np.quantile(samples,[.025,.975]).tolist())
    return result


def report(pred, threshold):
    out={}
    for ms in TIMES:
        t=str(ms)
        out[t]={}
        for kind in KINDS:
            out[t][kind]={"majority":metrics(pred,ms,kind,7),
                          "conservative":metrics(pred,ms,kind,threshold[t][kind]),
                          "threshold":threshold[t][kind]}
        out[t]["ordered_vs_summary"]={mode:compare(pred,ms,"ordered","summary",
            7 if mode=="majority" else threshold[t]["ordered"],
            7 if mode=="majority" else threshold[t]["summary"]) for mode in ("majority","conservative")}
        out[t]["ordered_vs_packet"]={mode:compare(pred,ms,"ordered","packet",
            7 if mode=="majority" else threshold[t]["ordered"],
            7 if mode=="majority" else threshold[t]["packet"]) for mode in ("majority","conservative")}
    return out


def physical(rows):
    admitted=[r for r in rows if r.get("gate")=="admitted"]
    return dict(n=len(rows),admitted=len(admitted),rejected=len(rows)-len(admitted),
                **{k:sum(bool(r["outcome"][k]) for r in admitted)
                   for k in ("strict","success","collision","high","released","alarm","stop")},
                mean_Ns=float(np.mean([r["normal_Ns"] for r in admitted])) if admitted else None)


def evaluate(rows,model,threshold,streams):
    data={}
    for stream in streams:
        pred=predictions(model,cohort(rows,stream))
        data[str(stream)]=dict(cases=pred,total=report(pred,threshold),
            surfaces={str(mu):report([r for r in pred if r["args"][-1]==mu],threshold)
                      for mu in sorted({r["args"][-1] for r in pred})},
            geometries={str(tuple(g)):report([r for r in pred if tuple(r["args"][1:4])==g],threshold)
                        for g in sorted({tuple(r["args"][1:4]) for r in pred})})
    return dict(physical=physical(rows),data=data,
                physical_surfaces={str(mu):physical([r for r in rows if r["args"][-1]==mu])
                                   for mu in sorted({r["args"][-1] for r in rows})})


def collect(task):
    path,inputs=task
    rows=[simulate(args) for args in inputs]
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(d.c.t.d.c.canonical(rows),preset=3))
    tmp.replace(path)
    print(path.name,len(rows),flush=True)


def write(path,result):
    path.write_text(json.dumps(result,allow_nan=False,sort_keys=True)+"\n",encoding="utf8",newline="\n")


def load(split,root):
    rows=a.shards(root)
    if [tuple(r["args"]) for r in rows]!=jobs(split):
        raise ValueError("missing or changed cohort")
    for i in range(0,len(rows),2):
        left,right=rows[i:i+2]
        if left["args"][:-1]!=right["args"][:-1] or any(left.get(k)!=right.get(k) for k in
                ("status","frame_hashes","candidate","gate","path_hash")):
            raise ValueError("surface changed perception or path")
    return rows


def run_collection(split,root,workers):
    root.mkdir(parents=True,exist_ok=True)
    args=jobs(split)
    tasks=[(root/f"{i:03}.xz",args[i:i+4]) for i in range(0,len(args),4)]
    if any(path.exists() for path,_ in tasks):
        raise ValueError("refusing overwrite")
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(collect,tasks))


def compact(split, root):
    # One reproducible raw archive per seed, preserving exact values and order.
    rows=load(split,root)
    temp=root/"packed"
    temp.mkdir(exist_ok=False)
    for i,seed in enumerate(SEEDS[split]):
        group=[r for r in rows if r["args"][4]==seed]
        (temp/f"{i:03}.xz").write_bytes(lzma.compress(d.c.t.d.c.canonical(group),preset=3))
    if load(split,temp)!=rows:
        raise ValueError("packing changed data")
    for path in root.glob("[0-9][0-9][0-9].xz"):
        path.unlink()
    for path in sorted(temp.glob("*.xz")):
        path.replace(root/path.name)
    temp.rmdir()
    if load(split,root)!=rows:
        raise ValueError("packed archives changed data")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("collect","compact","freeze","evaluate"))
    parser.add_argument("--split",choices=tuple(SEEDS))
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--workers",type=int,default=4)
    opt=parser.parse_args()
    root=opt.root
    if opt.action=="collect":
        if opt.split is None:
            parser.error("collect requires split")
        if opt.split=="holdout" and not (root/"model.json").exists():
            raise ValueError("freeze before holdout")
        run_collection(opt.split,root/opt.split,opt.workers)
    elif opt.action=="compact":
        if opt.split is None:
            parser.error("compact requires split")
        compact(opt.split,root/opt.split)
    elif opt.action=="freeze":
        tr,dev=(load(split,root/split) for split in ("train","dev"))
        model=train(tr)
        pred=predictions(model,cohort(dev,STREAMS[0]))
        thresholds=calibrate(pred)
        write(root/"model.json",dict(model=model,threshold=thresholds))
        write(root/"dev"/"summary.json",evaluate(dev,model,thresholds,STREAMS[:1]))
        write(root/"train"/"summary.json",dict(physical=physical(tr),counts={k:len(v["rows"]) for k,v in model.items()}))
    else:
        model=json.loads((root/"model.json").read_bytes())
        rows=load("holdout",root/"holdout")
        write(root/"holdout"/"summary.json",evaluate(rows,model["model"],model["threshold"],STREAMS))


if __name__=="__main__":
    main()
