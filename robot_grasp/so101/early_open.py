"""Test early jaw opening against the lift-end stop in paired simulations."""
import numpy as np

from robot_grasp.so101 import lift_stop as late

f = late.f
SIZES = {"dev": ((38,36),(46,44)), "holdout": ((33,30),(44,41),(52,54))}
SEEDS = {"dev":range(6211000,6211002),"holdout":range(6210100,6210108)}


def quiet(v):
    return len(v)==2 and all(0<=x<=.01 for x in v)


def trigger(forces):
    count = 0
    for i,v in enumerate(forces[90:574],91):
        count = count+1 if quiet(v) else 0
        if count==5:
            return i
    return None


class Trial(late.Trial):
    def measure_grip(self,obs,paths,enabled):
        self.early = enabled
        self.open_now = False
        self.first = None
        self.trace_forces = []
        record = super().measure_grip(obs,paths,True)
        record.update(first=self.first,forces=self.trace_forces)
        return record

    def closing_effort(self,grip,i):
        if self.open_now:
            return 150*(f.p.pick.OPEN-self.arm.opening())
        return super().closing_effort(grip,i)

    def sample_control(self,phase):
        if self.open_now:
            # Closing drive checks and model decisions no longer apply after opening.
            return f.p.PhysicalTrial.contact_sample(self,phase)
        return super().sample_control(phase)

    def should_stop(self):
        return self.open_now or super().should_stop()

    def contact_sample(self,phase):
        sample = super().contact_sample(phase)
        if phase=="lift":
            self.trace_forces.append(sample[0].tolist())
            n = len(self.trace_forces)
            if self.first is None and 95<=n<self.lift_end and all(map(quiet,self.trace_forces[-5:])):
                self.first = dict(step=n,prefix=self.prefix_digest.hexdigest())
                self.open_now = self.early
        return sample


def verify(row):
    a,b = row["runs"]
    if row["status"]!="admitted" or row["model"]!=f.s.DIGEST:
        raise ValueError("unexpected preflight or model")
    for x in (a,b):
        n = trigger(x["forces"])
        if (len(x["forces"])!=575 or x["forces"][-50:]!=x["boundary"]["forces"] or
                (x["first"] or {}).get("step")!=n or x["mass"]!=row["args"][-1]/1000 or
                bool(x["contacts_bad"])!=x["collision"]):
            raise ValueError("invalid lift evidence")
    if any(a[k]!=b[k] for k in ("first","decisions","switch","mass","inertia")):
        raise ValueError("changed prefix")
    if (n is None and a!=b) or a["forces"][:n]!=b["forces"][:n]:
        raise ValueError("unexpected divergence")
    for x in (a,b):
        early = x is b and n is not None and n<575
        if x["stop"]!=(early or late.empty(x["boundary"]["forces"])) or (x["stop"] and x["success"]):
            raise ValueError("unexpected stop")
    failed = a["boundary"]["rise"]<.01 and a["boundary"]["desk"]>.1
    def safe(x):
        return (x["stop"] and not x["collision"] and x["released"] and x["gap"]>=.05
                and len(x["rest"])==50 and all(load>.1 and speed<=.01 for load,speed in x["rest"]))
    return dict(failed=failed,trigger=n is not None,false_stop=b["stop"] and not failed,
                miss=failed and not b["stop"],lost=a["success"] and not b["success"],
                new_collision=b["collision"] and not a["collision"],late_collision=a["collision"],
                early_collision=b["collision"],late_safe=safe(a),early_safe=safe(b),
                late_success=a["success"],early_success=b["success"])


def jobs(split):
    return [(shape,w,h,seed,mass) for shape in f.s.SHAPES for mass in late.MASSES
            for w,h in SIZES[split] for seed in SEEDS[split]]


def summarize(rows,split):
    if [tuple(row["args"]) for row in rows]!=jobs(split):
        raise ValueError("incorrect cohort")
    report = {}
    for shape in f.s.SHAPES:
        for mass in late.MASSES:
            group = [row for row in rows if row["args"][0]==shape and row["args"][-1]==mass]
            checks = list(map(verify,group))
            stats = {k:sum(x[k] for x in checks) for k in checks[0]}
            for name,runs in zip(("late","early"),zip(*(x["runs"] for x in group))):
                stats[name+"_peak_N"] = max(r["peak"] for r in runs)
                stats[name+"_mean_xy_mm"] = float(np.mean([r["xy_mm"] for r in runs]))
            report[f"{shape}_{mass}"] = dict(stats,n=len(group))
    return report


def worker(args):
    return late.simulate(*args,trial_type=Trial)


if __name__=="__main__":
    late.main(__doc__,jobs,worker,summarize)
