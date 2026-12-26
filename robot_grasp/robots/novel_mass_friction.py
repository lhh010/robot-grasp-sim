"""Paired mass/friction and two calibrated grip commands, actual physics."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.robots import novel_force_calibration as cal

pick=cal.pick
ARMS=cal.ARMS
GRIPS=(.46,.60)
DOMAINS=((.05,1.6),(.05,1.),(.10,1.6),(.10,1.))
DIMS={"dev":((55,23,17),(53,27,20),(60,31,22),(65,37,25)),
      "holdout":((56,24,19),(52,26,21),(59,30,20),(64,33,24),(69,38,27))}
SEEDS={"dev":tuple(range(6001000,6001004)),"holdout":tuple(range(6000100,6000112))}


def domain_key(mass,mu):
    return f"{round(mass*1000)}g_mu{mu:.1f}"


def configure(e,mass,mu):
    m=e.m
    m.body_mass[e.body]=mass
    m.body_inertia[e.body]=e.inertia0*(mass/e.mass0)
    m.geom_friction[e.object_geom]=[mu,.01,.001]
    mj.mj_setConst(m,e.d)
    assert m.body_mass[e.body]==mass
    return dict(mass_kg=float(m.body_mass[e.body]),inertia=m.body_inertia[e.body].tolist(),
                geom_friction=m.geom_friction[e.object_geom].tolist())


class Trial(cal.Calibration):
    def __init__(self,arm,item):
        super().__init__(arm,item)
        self.mass0=float(self.m.body_mass[self.body])
        self.inertia0=self.m.body_inertia[self.body].copy()
        assert self.mass0==.05

    def execute(self,paths):
        self.effective={}
        return super().execute(paths)

    def contact_sample(self,phase):
        normal,desk,bad=super().contact_sample(phase)
        d,m=self.d,self.m
        for c in d.contact:
            if c.efc_address<0 or self.object_geom not in c.geom:
                continue
            g=int(c.geom[1] if c.geom[0]==self.object_geom else c.geom[0])
            body=int(m.geom_bodyid[g])
            kind=("desk" if g==self.desk else
                  ("left" if body==self.arm.fingers[0] else "right") if body in self.arm.fingers else "other")
            key=(kind,g,int(c.dim),tuple(map(float,c.friction)))
            self.effective[key]=self.effective.get(key,0)+1
        return normal,desk,bad

    def run_config(self,obs,paths,grip,mass,mu):
        config=configure(self,mass,mu)
        run=self.measure_grip(obs,paths,grip)
        run["physical"]=config
        run["contacts"]=[dict(kind=k,geom=g,dim=dim,friction=list(f),solver_contact_count=n)
                         for (k,g,dim,f),n in sorted(self.effective.items())]
        return run


def run_arm(e,obs):
    configure(e,*DOMAINS[0])
    e.reset_observation(obs)
    p=obs["candidate"]
    if p is None:
        return dict(status="no_candidate",runs={})
    h=max(.013,p["tcp_z_guess_m"])
    if min(e.overlaps(obs["observation"]["top_m"],h))<.005:
        return dict(status="overlap_reject",runs={})
    paths,gate=e.plan_gate(dict(p,tcp_z_guess_m=h))
    if gate["status"]!="admitted":
        return dict(status=gate["status"],gate=gate,runs={})
    hashes={phase:hashlib.sha256(np.asarray(q,dtype="<f8").tobytes()).hexdigest()
            for phase,q in paths}
    values={domain_key(m,mu):[e.run_config(obs,paths,g,m,mu) for g in GRIPS]
            for m,mu in DOMAINS}
    return dict(status=gate["status"],gate=gate,height=h,paths=hashes,runs=values)


def block(job):
    split,i,start,out=job
    item=pick.vision.Fixture(f"{split}_{i}","box",DIMS[split][i])
    m=pick.vision.scene(item)
    pick.physics(m,m.geom("desk").id,m.geom("shape").id)
    d=mj.MjData(m)
    arms={arm:Trial(arm,item) for arm in ARMS}
    rows=[]
    with mj.Renderer(m,height=pick.vision.PIXELS,width=pick.vision.PIXELS) as renderer:
        for seed in SEEDS[split][start:start+2]:
            obs=pick.observed_fixture(item,seed,m,d,renderer)
            rows.append(dict(input=obs,arms={k:run_arm(e,obs) for k,e in arms.items()}))
    validate(rows,split,complete=False)
    (out/f"{item.key}-{start:02}.json.gz").write_bytes(gzip.compress(
        json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print(split,item.key,start,"complete",flush=True)


def validate(rows,split,complete=True):
    want={(f"{split}_{i}",s):dim for i,dim in enumerate(DIMS[split]) for s in SEEDS[split]}
    keys={(r["input"]["identity"],r["input"]["seed"]) for r in rows}
    assert len(keys)==len(rows) and (keys==set(want) if complete else keys<=set(want))
    for c in rows:
        o=c["input"]
        assert tuple(o["dimensions_mm"])==want[o["identity"],o["seed"]] and set(c["arms"])==set(ARMS)
        for arm,a in c["arms"].items():
            if a["status"]!="admitted":
                assert not a["runs"]
                continue
            assert set(a["runs"])=={domain_key(*d) for d in DOMAINS}
            assert len({x["initial"] for runs in a["runs"].values() for x in runs})==1
            for mass,mu in DOMAINS:
                runs=a["runs"][domain_key(mass,mu)]
                assert tuple(x["grip"] for x in runs)==GRIPS
                for x in runs:
                    r=x["result"]
                    h=np.asarray(o["dimensions_mm"])/2000
                    analytic=mass/3*np.array([h[1]**2+h[2]**2,h[0]**2+h[2]**2,h[0]**2+h[1]**2])
                    assert x["physical"]["mass_kg"]==mass and np.allclose(x["physical"]["inertia"],analytic,rtol=1e-10,atol=1e-14)
                    assert x["physical"]["geom_friction"]==[mu,.01,.001]
                    assert r["success"]==bool(r["lift"] and r["release"]["released"] and r["placement"] and not r["collision"])
                    assert r["placement"]==pick.support.placement(r["settle"],r["release"]["released"])
                    assert any(z["kind"]=="desk" for z in x["contacts"])
                    for z in x["contacts"]:
                        if z["kind"] in ("left","right","desk"):
                            assert z["dim"]==4 and np.allclose(z["friction"][:2],[mu,mu],rtol=0,atol=1e-12),z
                        assert z["solver_contact_count"]>0
                    for w in ("close","lift"):
                        assert len(x["windows"][w])==cal.WINDOW
                        for t in x["windows"][w]:
                            assert t["ctrl"]==[-x["grip"]]*(1 if arm=="panda" else 2)
                            assert np.isfinite(np.asarray([t[k] for k in cal.FIELDS])).all()


def flags(r):
    return dict(strict=r["success"],collision=r["collision"],
                release_failure=not r["release"]["released"],high_load=r["peak_finger_N"]>2)


def metric(rs,arm):
    return dict(n=len(rs),admitted=sum(x is not None for x in rs),
        strict=sum(x is not None and x["result"]["success"] for x in rs),
        lifted=sum(x is not None and x["result"]["lift"] for x in rs),
        collision=sum(x is not None and x["result"]["collision"] for x in rs),
        mutual=sum(x is not None and any(set(c["bodies"])==set(pick.pre.ARMS[arm].fingers)
              for c in x["result"]["collisions"]) for x in rs),
        release_failure=sum(x is not None and not x["result"]["release"]["released"] for x in rs),
        high_load=sum(x is not None and x["result"]["peak_finger_N"]>2 for x in rs),
        peak_N=max((x["result"]["peak_finger_N"] for x in rs if x is not None),default=None),
        close_no_contact=sum(x is not None and max(max(t["normal"]) for t in x["windows"]["close"])<=.01 for x in rs),
        effective={kind:sorted({tuple(z["friction"]) for x in rs if x is not None for z in x["contacts"] if z["kind"]==kind})
                 for kind in ("desk","left","right","other")})


def pair_metrics(pairs,arm):
    cols=list(zip(*pairs)) if pairs else ([],[])
    out={str(g):metric(c,arm) for g,c in zip(GRIPS,cols)}
    c={k:dict(new=0,removed=0) for k in ("strict","collision","release_failure","high_load")}
    for old,new in pairs:
        if old is None:
            assert new is None
            continue
        b,x=flags(old["result"]),flags(new["result"])
        for k in c:
            c[k]["new"]+=int(x[k] and not b[k]);c[k]["removed"]+=int(b[k] and not x[k])
    oracle=sum(any(x is not None and x["result"]["success"] for x in p) for p in pairs)
    best=max(out[str(g)]["strict"] for g in GRIPS)
    return dict(grips=out,paired=c,oracle=oracle,best_fixed=best,headroom=oracle-best)


def describe(rows):
    out={}
    for arm in ARMS:
        by={}
        all_pairs=[]
        for m,mu in DOMAINS:
            key=domain_key(m,mu)
            pairs=[c["arms"][arm]["runs"].get(key,[None,None]) for c in rows]
            by[key]=pair_metrics(pairs,arm)
            all_pairs+=pairs
        out[arm]=dict(domains=by,all=pair_metrics(all_pairs,arm))
    return out


def summarize(rows,split):
    validate(rows,split)
    return dict(split=split,totals=describe(rows),
                by_identity={k:describe([r for r in rows if r["input"]["identity"]==k]) for k in sorted({r["input"]["identity"] for r in rows})},
                by_seed={str(s):describe([r for r in rows if r["input"]["seed"]==s]) for s in SEEDS[split]})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=tuple(DIMS),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if not a.read:
        jobs=[(a.split,i,j,a.out) for i in range(len(DIMS[a.split])) for j in range(0,len(SEEDS[a.split]),2)]
        with ProcessPoolExecutor(a.workers) as pool:
            list(pool.map(block,jobs))
    report=summarize(cal.load(a.read or a.out),a.split)
    (a.out/"summary.json").write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    main()
