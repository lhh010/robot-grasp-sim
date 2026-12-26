"""Independently commanded TCP pickup and destination with physical paired scoring."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import novel_actions as a
from robot_grasp.robots import novel_height_pick as pick
from robot_grasp.vision import novel_depth_proposals as vision

DIMS={"dev":((50,23,18),(54,25,20),(48,27,17),(60,30,21)),
      "holdout":((51,24,18),(57,26,19),(46,28,20),(59,30,22),(65,35,24))}
SEEDS={"dev":tuple(range(5951000,5951004)),"holdout":tuple(range(5950100,5950112))}
MODES=("baseline","lower_dest","higher_pick","both","old_coupled13")
CONTRASTS=(("baseline","lower_dest"),("higher_pick","both"),
           ("baseline","higher_pick"),("lower_dest","both"),("baseline","old_coupled13"))
GRIP=.46


def heights(p):
    if p is None:
        return {m:None for m in MODES}
    v=float(p["tcp_z_guess_m"])
    lo,hi=max(v,.012),max(v,.013)
    d7,d4=lo+.007,lo+.004
    return dict(zip(MODES,((lo,d7),(lo,d4),(hi,d7),(hi,d4),(hi,hi+.007))))


def bottom_z(z,rot,half):
    return float(z-np.abs(np.asarray(rot).reshape(3,3)[2])@np.asarray(half))


class FactorTrial(a.ActionTrial):
    grip=GRIP

    def plan(self):
        h=self.candidate["tcp_z_guess_m"]
        clearance=.007 if self.destination==h+.007 else self.destination-h
        return super().plan(place_clearance=clearance)

    def execute(self,paths):
        self.boundary={}
        self.prefix=hashlib.sha256()
        self.prefix_done=False
        self.low_run=None
        self.low_count=0
        self.prior_stage=None
        self.last_detail=None
        self.before_support_low=None
        result=super().execute(paths)
        self.audit=dict(boundary=self.boundary,unconfirmed_low_at_support=self.before_support_low,
                        preplace_prefix=self.prefix.hexdigest(),preplace_complete=self.prefix_done,
                        duration_s=float(self.d.time))
        return result

    def contact_sample(self,phase):
        f,desk,bad=super().contact_sample(phase)
        d,m=self.d,self.m
        rot=d.geom_xmat[self.object_geom]
        curr=dict(step=self.idx,phase=phase,solve_s=float(self.pre[0]),
                  bottom_m=bottom_z(d.geom_xpos[self.object_geom,2],rot,m.geom_size[self.object_geom]),
                  hand_xyz_m=self.detail["row"][18:21],
                  jaw_N=list(map(float,f)),desk_N=float(desk))
        if phase!=self.prior_stage and self.last_detail is not None:
            if self.prior_stage=="carry":
                self.boundary["last_carry"]=self.last_detail
                self.prefix_done=True
            if self.prior_stage=="place":
                self.boundary["last_place"]=self.last_detail
            if phase=="release":
                self.boundary["first_release"]=curr
        if not self.prefix_done:
            self.prefix.update(bytes.fromhex(pick.support.state_digest(d.qpos,d.qvel,d.ctrl)))
        if self.lift_seen and phase not in ("release","retreat") and max(f)<=.01:
            if self.low_count==0:
                self.low_run=curr
            self.low_count+=1
            if self.low_count==10:
                self.boundary.setdefault("loss_start",self.low_run)
                self.boundary.setdefault("loss_confirmed",curr)
        else:
            self.low_count=0
            self.low_run=None
        if self.lift_seen and desk>.05 and "first_support" not in self.boundary:
            self.boundary["first_support"]=curr
            if 0<self.low_count<10:
                self.before_support_low=dict(first=self.low_run,count=self.low_count)
        if "first_mutual" in self.events and self.events["first_mutual"]["row"][0]==self.idx:
            self.boundary["first_mutual"]=curr
        self.prior_stage,self.last_detail=phase,curr
        return f,desk,bad


def endpoint_heights(e,paths):
    d=mj.MjData(e.m)
    ends={}
    prefix=hashlib.sha256()
    for phase,path in paths:
        if phase in ("approach","lower","close","lift","carry"):
            prefix.update(np.asarray(path,dtype="<f8").tobytes())
        if phase not in ("lower","close","place","release"):
            continue
        d.qpos[:e.arm.n]=path[-1]
        mj.mj_kinematics(e.m,d)
        hand=e.arm.hand
        xyz=d.xpos[hand]+d.xmat[hand].reshape(3,3)@e.arm.tcp
        ends[phase]=float(xyz[2])
    return ends,prefix.hexdigest()


def trial(e,obs,pair):
    e.reset_observation(obs)
    e.grip=GRIP
    base=dict(arm=e.robot,seed=obs["seed"],identity=obs["identity"],
              initial_hash=e.initial_hash,nominal_grip_N=GRIP)
    p=obs["candidate"]
    if p is None:
        return dict(**base,status="width_or_perception_reject",success=False)
    h,dest=pair
    e.destination=dest
    candidate=dict(p,tcp_z_guess_m=h)
    overlaps=e.overlaps(obs["observation"]["top_m"],h)
    base.update(candidate=candidate,pick_tcp_m=h,place_release_tcp_m=dest,
                original_height_m=p["tcp_z_guess_m"],changed=h!=p["tcp_z_guess_m"],overlap_m=overlaps)
    if min(overlaps)<.005:
        return dict(**base,status="overlap_reject",success=False)
    paths,gate=e.plan_gate(candidate)
    base["preflight"]=gate
    if gate["status"]!="admitted":
        return dict(**base,status=gate["status"],success=False)
    ends,plan_prefix=endpoint_heights(e,paths)
    assert all(abs(ends[k]-v)<.00010 for k,v in (("lower",h),("close",h),("place",dest),("release",dest))),ends
    return dict(**base,planned_tcp_z_m=ends,plan_prefix=plan_prefix,**e.execute(paths))


def pack(e,r):
    x=a.pack(e,r)
    x["audit"]=e.audit if r["status"]=="executed" else None
    return x


def fixtures(split):
    return tuple(vision.Fixture(f"{split}_{i}","box",dims) for i,dims in enumerate(DIMS[split]))


def run(split,indices,out):
    out.mkdir(parents=True,exist_ok=True)
    for i in indices:
        item=fixtures(split)[i]
        m=vision.scene(item)
        pick.physics(m,m.geom("desk").id,m.geom("shape").id)
        d=mj.MjData(m)
        e=FactorTrial(item)
        batch=[]
        with mj.Renderer(m,height=vision.PIXELS,width=vision.PIXELS) as renderer:
            for seed in SEEDS[split]:
                obs=pick.observed_fixture(item,seed,m,d,renderer)
                unique={}
                values=[]
                aliases={}
                for mode,pair in heights(obs["candidate"]).items():
                    if pair not in unique:
                        unique[pair]=len(values)
                        values.append(pack(e,trial(e,obs,pair)))
                    aliases[mode]=unique[pair]
                batch.append(dict(input=obs,aliases=aliases,values=values))
        integrity(batch,split,(i,))
        # Four seed blocks per compact archive, no duplicate physical lanes.
        for j in range(0,len(batch),4):
            (out/f"{item.key}-part{j//4}.json.gz").write_bytes(gzip.compress(json.dumps(batch[j:j+4],sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
        print(split,item.key,"complete",flush=True)


def lane(c,mode):
    return c["values"][c["aliases"][mode]]


def integrity(rows,split,indices=None):
    if indices is None:
        indices=range(len(DIMS[split]))
    expected={(fixtures(split)[i].key,s) for i in indices for s in SEEDS[split]}
    assert len(rows)==len(expected) and {(c["input"]["identity"],c["input"]["seed"]) for c in rows}==expected
    for c in rows:
        hh=heights(c["input"]["candidate"])
        assert set(c["aliases"])==set(MODES)
        assert len(c["values"])==len(set(hh.values()))
        assert len({x["result"]["initial_hash"] for x in c["values"]})==1
        for m,pair in hh.items():
            x=lane(c,m); r=x["result"]
            assert r["seed"]==c["input"]["seed"] and r["identity"]==c["input"]["identity"]
            if pair is not None:
                assert (r["pick_tcp_m"],r["place_release_tcp_m"])==pair
            for n,p in hh.items():
                assert (c["aliases"][m]==c["aliases"][n])==(pair==p)
            if r["status"]!="executed":
                assert not r["success"] and x["audit"] is None
                continue
            assert r["success"]==bool(r["lift"] and r["release"]["released"] and r["placement"] and not r["collision"])
            assert r["placement"]==pick.support.placement(r["settle"],r["release"]["released"])
            assert x["audit"]["preplace_complete"]
            for k in ("loss_start","loss_confirmed","first_mutual"):
                assert (k in x["audit"]["boundary"])==(k in x["trace"]["events"])
                if k in x["audit"]["boundary"]:
                    assert x["audit"]["boundary"][k]["step"]==x["trace"]["events"][k]["row"][0]
            for n,p in hh.items():
                y=lane(c,n)
                if p is not None and pair[0]==p[0] and y["result"]["status"]=="executed":
                    assert r["plan_prefix"]==y["result"]["plan_prefix"]
                    assert x["audit"]["preplace_prefix"]==y["audit"]["preplace_prefix"]


def labels(x):
    r=x["result"]; executed=r["status"]=="executed"
    return dict(strict=bool(r["success"]),collision=bool(r.get("collision",False)),
                release_failure=bool(executed and not r["release"]["released"]),
                high_load=bool(executed and r["peak_finger_N"]>2.),reject=not executed)


def chronology(x):
    if x["audit"] is None:
        return "rejected"
    b=x["audit"]["boundary"]
    if "loss_start" not in b:
        return "no_confirmed_loss"
    if "first_support" not in b:
        return "loss_no_support"
    s,l=b["first_support"]["step"],b["loss_start"]["step"]
    return "loss_before_support" if l<s else ("loss_at_support" if l==s else "loss_after_support")


def metrics(xs):
    out=a.metrics([x["result"] for x in xs])
    out.update(high_load=sum(labels(x)["high_load"] for x in xs),
               chronology=dict(Counter(chronology(x) for x in xs)),
               loss_phase=dict(Counter(x["audit"]["boundary"]["loss_start"]["phase"] for x in xs if x["audit"] is not None and "loss_start" in x["audit"]["boundary"])),
               mutual=sum(x["audit"] is not None and "first_mutual" in x["audit"]["boundary"] for x in xs),
               duration_s=sum(x["audit"]["duration_s"] for x in xs if x["audit"] is not None))
    return out


def compare(rows,old,new):
    pairs=[(lane(c,old),lane(c,new)) for c in rows]
    b=[labels(x) for x,y in pairs]; r=[labels(y) for x,y in pairs]
    return dict(effective_different=sum(c["aliases"][old]!=c["aliases"][new] for c in rows),
                **{k:dict(new=sum(y[k] and not x[k] for x,y in zip(b,r)),
                           removed=sum(x[k] and not y[k] for x,y in zip(b,r))) for k in b[0]})


def select(rows):
    cs={m:compare(rows,"baseline",m) for m in MODES[1:]}
    qualified=[m for m,c in cs.items() if c["strict"]["new"]>0 and c["strict"]["removed"]==0 and
               not any(c[k]["new"] for k in ("collision","release_failure","high_load","reject"))]
    return max(qualified,key=lambda m:(cs[m]["strict"]["new"],cs[m]["collision"]["removed"],-MODES.index(m))) if qualified else None


def describe(rows):
    return dict(n=len(rows),assigned=len(rows)*len(MODES),effective=sum(len(c["values"]) for c in rows),
                executed=sum(x["result"]["status"]=="executed" for c in rows for x in c["values"]),
                totals={m:metrics([lane(c,m) for c in rows]) for m in MODES},
                contrasts={f"{u}->{v}":compare(rows,u,v) for u,v in CONTRASTS},
                versus_baseline={m:compare(rows,"baseline",m) for m in MODES[1:]})


def summarize(rows,split):
    integrity(rows,split)
    out=describe(rows)
    out.update(split=split,selected=select(rows) if split=="dev" else None,
               by_identity={i.key:describe([c for c in rows if c["input"]["identity"]==i.key]) for i in fixtures(split)},
               by_seed={str(s):describe([c for c in rows if c["input"]["seed"]==s]) for s in SEEDS[split]})
    return out


def load(path):
    return [c for f in sorted(path.glob("*.json.gz")) for c in json.loads(gzip.decompress(f.read_bytes()))]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=tuple(DIMS),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--indices",type=int,nargs="+")
    p.add_argument("--read",type=Path)
    ns=p.parse_args()
    if ns.read:
        ns.out.mkdir(parents=True,exist_ok=True)
        (ns.out/"summary.json").write_text(json.dumps(summarize(load(ns.read),ns.split),sort_keys=True,indent=2)+"\n")
    else:
        run(ns.split,ns.indices if ns.indices is not None else range(len(DIMS[ns.split])),ns.out)

if __name__=="__main__":
    main()
