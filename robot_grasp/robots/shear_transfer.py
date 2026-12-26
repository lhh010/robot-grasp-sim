"""Material holdout via paired SO-101 trajectories with a single branch at 100 ms."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robot_grasp.robots import shear_channel as c

b,p = c.b,c.p
DIMS = {"dev": ((53,25,19),(59,32,21)),
        "holdout": ((52,25,18),(58,27,20),(56,31,21),(65,34,23),(68,37,25))}
SEEDS = {"dev":range(6051000,6051004),"holdout":range(6050100,6050112)}
PHYSICS = {f"{g}g_mu{mu}":(g/1000,mu) for g in (75,90,110) for mu in (1.,1.3)}
MODES = ("low","always","shear","noisy","fallback","learned")
REPEATS = 512


class BranchTrial(b.ShearTrial):
    def should_boost(self):
        return self.mode=="always"


def block(job):
    b.collect_block(job,DIMS,SEEDS,BranchTrial,MODES[:2],physics=PHYSICS)


def collect(split,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(split,i,j,out) for i in range(len(DIMS[split])) for j in range(0,len(SEEDS[split]),2)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def validate(rows,split):
    expected = {(f"{split}_{i}",s):dims for i,dims in enumerate(DIMS[split]) for s in SEEDS[split]}
    p.validate_pairs(rows,expected,arms=("so101",),physics=PHYSICS,grips=(b.LOW,b.LOW))
    for row in rows:
        for low,always in row["arms"]["so101"]["values"].values():
            if low["windows"]!=always["windows"] or low["shear_N"]!=always["shear_N"]:
                raise ValueError("different observations before switch")
            b.boost(low["shear_N"])
            for r,mode,steps,grip in ((low,"low",0,b.LOW),(always,"always",1850,b.HIGH)):
                if (r["mode"],r["high_steps"],r["end_grip"],r["hold_steps"])!=(mode,steps,grip,2310):
                    raise ValueError("invalid branch schedule")


def choices(obs,samples,model):
    rng = np.random.default_rng([6050,obs["seed"],int(obs["identity"].split("_")[-1])])
    x = np.stack([c.features(c.receive(samples[:3],rng)) for _ in range(REPEATS)])
    y = (x-model["center"])/model["scale"]
    w = np.asarray(model["weights"])
    learned = c.logistic(w[0]+y@w[1:])>=model["threshold"]
    noisy = x[:,2]>.735
    return dict(low=0.,always=1.,shear=float(b.boost(samples)),noisy=float(noisy.mean()),
                fallback=float((noisy|(x[:,0]==0)).mean()),learned=float(learned.mean()))

def replay(row,key,model):
    obs = row["input"]
    low,always = row["arms"]["so101"]["values"].get(key,[None,None])
    a,z = p.flags(low),p.flags(always)
    rates = choices(obs,low["shear_N"],model) if low else dict.fromkeys(MODES,0.)
    oracle = a["strict"] or z["strict"]
    scores = {}
    for mode,q in rates.items():
        metrics = {k:(1-q)*a[k]+q*z[k] for k in a}
        metrics.update(boost=q,decision_loss=oracle-metrics["strict"])
        scores[mode] = metrics
    return dict(identity=obs["identity"],seed=obs["seed"],physics=key,oracle=oracle,
                low_only=a["strict"] and not z["strict"],boost_only=z["strict"] and not a["strict"],
                both_fail=low is not None and not oracle,reject=low is None,modes=scores)


def describe(records):
    summary = dict(n=len(records))
    for field in ("oracle","low_only","boost_only","both_fail","reject"):
        summary[field] = sum(r[field] for r in records)
    summary["modes"] = {m:{k:float(np.mean([r["modes"][m][k] for r in records]))
                           for k in records[0]["modes"][m]} for m in MODES}
    return summary


def interval(records,split):
    blocks = np.array([np.mean([r["modes"]["learned"]["strict"]-r["modes"]["fallback"]["strict"]
                      for r in records if r["seed"]==s]) for s in SEEDS[split]])
    indices = np.random.default_rng(6051).integers(len(blocks),size=(10000,len(blocks)))
    return dict(delta=float(blocks.mean()),interval=np.quantile(blocks[indices].mean(axis=1),[.025,.975]).tolist())


def summarize(rows,split):
    validate(rows,split)
    model = c.frozen()
    records = [replay(r,k,model) for r in rows for k in PHYSICS]
    return dict(model_sha256=c.DIGEST,draws_per_case=REPEATS,all=describe(records),
                learned_minus_fallback=interval(records,split),
                by_physics={k:describe([r for r in records if r["physics"]==k]) for k in PHYSICS},
                records=records)


if __name__=="__main__":
    c.run_cli(__doc__,DIMS,collect,summarize)
