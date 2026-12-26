"""Early versus lift-triggered grip settings for slippery 110 g boxes."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from robot_grasp.robots import shear_boost as b
from robot_grasp.robots.heavy_lift import run_cli

p = b.p
DIMS = {"dev": ((54,24,19),(60,33,22)),
        "holdout": ((50,25,18),(56,27,20),(59,31,21),(63,35,23),(67,38,25))}
SEEDS = {"dev":range(6061000,6061004),"holdout":range(6060100,6060112)}
KEY = "110g_mu1.0"
MODES = {"late75":(.60,.75),"late85":(.60,.85),"early75":(.75,.75),"early85":(.85,.85)}


class TimingTrial(p.PhysicalTrial):
    def measure_grip(self,obs,paths,mode):
        start,self.target = MODES[mode]
        self.after = 0
        record = super().measure_grip(obs,paths,start)
        record.update(mode=mode,target=self.target,after=self.after)
        return record

    def contact_sample(self,phase):
        sample = super().contact_sample(phase)
        if phase=="lift" and self.count["lift"]==50:
            self.nominal = self.target
        elif phase in ("carry","place") or (phase=="lift" and self.count["lift"]>50):
            drive = -self.signs*self.d.qfrc_actuator[self.dofs]
            if not np.allclose(drive,self.target,atol=1e-12,rtol=0):
                raise ValueError("target not applied")
            self.after += 1
        return sample


def block(job):
    b.collect_block(job,DIMS,SEEDS,TimingTrial,tuple(MODES),physics={KEY:(.11,1.)})


def collect(split,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(split,i,j,out) for i in range(len(DIMS[split])) for j in range(0,len(SEEDS[split]),2)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def runs(row):
    return row["arms"]["so101"]["values"].get(KEY,[None]*4)


def validate(rows,split):
    expected = {(f"{split}_{i}",s):dims for i,dims in enumerate(DIMS[split]) for s in SEEDS[split]}
    p.validate_pairs(rows,expected,arms=("so101",),physics={KEY:(.11,1.)},
                     grips=tuple(v[0] for v in MODES.values()))
    for row in rows:
        group = runs(row)
        if not group[0]:
            continue
        if group[0]["windows"]!=group[1]["windows"]:
            raise ValueError("late schedules differ before switch")
        for mode,r in zip(MODES,group):
            if (r["mode"],r["target"],r["after"])!=(mode,MODES[mode][1],1850):
                raise ValueError("invalid drive schedule")

def summarize(rows,split):
    validate(rows,split)
    flags = {m:[p.flags(r) for r in group] for m,group in zip(MODES,zip(*(runs(row) for row in rows)))}
    counts = {m:{k:sum(x[k] for x in col) for k in col[0]} for m,col in flags.items()}
    seeds = SEEDS[split]
    indices = np.random.default_rng(6061).integers(len(seeds),size=(10000,len(seeds)))
    comparisons = {}
    for left,right in (("late75","late85"),("early75","early85"),("late75","early75"),("late85","early85")):
        pairs = list(zip(flags[left],flags[right]))
        paired = {k:dict(new=sum(y[k] and not x[k] for x,y in pairs),
                         removed=sum(x[k] and not y[k] for x,y in pairs)) for k in pairs[0][0]}
        delta = np.array([np.mean([int(y["strict"])-int(x["strict"]) for (x,y),r in zip(pairs,rows)
                                  if r["input"]["seed"]==s]) for s in seeds])
        comparisons[left+"_to_"+right] = dict(paired=paired,delta=float(delta.mean()),
            interval=np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist())
    return dict(n=len(rows),modes=counts,comparisons=comparisons,
                oracle=sum(any(f["strict"] for f in group) for group in zip(*flags.values())))


if __name__=="__main__":
    run_cli(__doc__,DIMS,collect,summarize)
