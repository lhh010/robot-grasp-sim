"""Simulation-only symmetric lift retiming under the alpha.69 gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import numpy as np

from robot_grasp.so101 import acceleration_contrast as a

f = a.f
ROOT = Path("experiments/balanced_lift")
MODES = ("stock", "balanced")


def jobs():
    return [("preflight", shape,w,h,k,m,1.) for k in (9279100,9279101)
            for shape,w,h in (("box",36,43),("box",49,52),("cylinder",46,51))
            for m in (135,155)]


def retime(path):
    if len(path)!=576:
        raise ValueError("unexpected duration")
    u = np.linspace(0.,1.,len(path))
    t = u + .24*np.sin(6*np.pi*u)*np.sin(np.pi*u)**2/(6*np.pi)
    if np.any(np.diff(t)<=0):
        raise ValueError("non-monotone command")
    return np.column_stack([np.interp(t,u,q) for q in path.T])


class Balanced(f.Observer):
    def measure_grip(self, obs, paths, mode):
        changed = [(k,retime(q) if k=="lift" else q) for k,q in paths]
        return super().measure_grip(obs,changed,mode)


def simulate(args, mode):
    row = f.j.a.simulate(args[:6],f.Observer if mode=="stock" else Balanced,("drive95",))
    result = dict(args=args,status=row["decision"]["status"],candidate=row["decision"]["candidate"],
                  frames=[f.j.d.c.t.f.a.sha(f.j.d.c.t.f.a.decode(x)) for x in row["frames"]])
    if not row["results"]:
        return result
    arm = row["results"]["drive95"]
    result.update(gate=arm["status"],path_hash=arm.get("path_hash"))
    if arm["status"]!="admitted":
        return result
    run = f.j.a.run_of(row,"drive95")
    f.j.d.verify(run,run,"drive95")
    info = run["intervention"]
    plan = info["planned"]
    loss = run["telemetry"]["events"].get("bilateral_loss5")
    result.update(before=run["before"], plan=plan, trajectory=run["trajectory"],
                  trace=run["joints"], vertical=run["vertical"], outcome=f.j.a.outcome(run),
                  abort=(info["abort"] or {}).get("step"),
                  early_open=plan["close"]+run["first"]["step"] if run["first"] else None,
                  loss=loss,drive100=run["drive100"],mixed=run["mixed"])
    return result


def check(pair,args):
    x,y = (pair[k] for k in MODES)
    for row in (x,y):
        if tuple(row["args"])!=tuple(args):
            raise ValueError("assignment")
    for key in ("frames","status","candidate","gate","path_hash","before","plan","drive100"):
        if x.get(key)!=y.get(key):
            raise ValueError("unpaired "+key)
    if x.get("gate")!="admitted":
        return
    def prefix(r):
        return [z for z in r["trace"] if z[0]<=r["plan"]["close"]]
    if prefix(x)!=prefix(y):
        raise ValueError("different close")
    if x["plan"]["lift"]-x["plan"]["close"]!=575:
        raise ValueError("lift duration")


def collect(task):
    path,args = task
    pair = {mode:simulate(args,mode) for mode in MODES}
    check(pair,args)
    path.write_bytes(lzma.compress(json.dumps(pair,allow_nan=False).encode(),preset=3))


def safe(row):
    z = row.get("outcome",{})
    return bool(z.get("strict") and z["released"] and not z["alarm"] and not z["stop"]
                and row["early_open"] is None and not (row["loss"] and row["loss"]["phase"] in ("lift","carry")))


def summarize(pairs):
    for pair,args in zip(pairs,jobs(),strict=True):
        check(pair,args)
    report = {}
    for mode in MODES:
        rows = [x[mode] for x in pairs]
        physical = {k:sum(bool(r.get("outcome",{}).get(k)) for r in rows)
                    for k in ("strict","released","alarm","high","collision","stop")}
        physical["safe"] = sum(map(safe,rows))
        physical["peak"] = max((r["outcome"]["peak"] for r in rows if "outcome" in r),default=None)
        obs = [{s:a.examine(r,s) for s in ("ideal","stress")} for r in rows]
        times = {}
        for ms in map(str,a.TIMES):
            def metric(x):
                z = x["stress"][ms]
                stress = z.get("aligned",{})
                sd = stress.get("fit",{}).get("trend",{}).get("joint_pads_sd_g")
                return dict(n=stress.get("n",0),eligible=a.eligible(z),sd_g=sd,
                            detrend_energy=x["ideal"][ms].get("aligned",{}).get("detrend_energy"))
            values = [metric(x) for x in obs]
            times[ms] = dict(cases=values,minimum=min(x["n"] for x in values),
                             qualifying=sum(x["eligible"] for x in values))
        report[mode] = dict(physics=physical,times=times)
    report["wrist_max_mm"] = [max((abs(x[4]-y[4])*1000 for x,y in
        zip(p["stock"].get("trace",[]),p["balanced"].get("trace",[]),strict=True)),default=None) for p in pairs]
    first = report["balanced"]["times"]["240"]
    report["passed"] = all(report[m]["physics"]["safe"]==12 for m in MODES) and first["minimum"]>=5 and first["qualifying"]>=6
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("collect","verify"))
    parser.add_argument("--root",type=Path,default=ROOT)
    o=parser.parse_args()
    out=o.root/"preflight"
    if o.action=="collect":
        out.mkdir(exist_ok=True,parents=True)
        if any(out.iterdir()):
            raise ValueError("use fresh output")
        with ProcessPoolExecutor(3) as pool:
            list(pool.map(collect,[(out/f"{i:02}.xz",x) for i,x in enumerate(jobs())]))
    report=summarize([json.loads(lzma.decompress(p.read_bytes())) for p in sorted(out.glob("*.xz"))])
    path=out/"summary.json"
    if o.action=="collect":
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",newline="\n")
    else:
        a.check_replay(report,json.loads(path.read_bytes()))
    print("passed",report["passed"])
