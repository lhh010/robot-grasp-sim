"""SO-101 one-shot vertical load relief, after an existing place abort only."""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import guarded_withdrawal as g

f, v, c, MASSES = g.f, g.v, g.c, g.MASSES
SIZES = {"dev": ((37,35),(51,50)), "holdout": ((35,32),(41,39),(46,48),(50,52),(55,57))}
SEEDS = {"dev": range(6311000,6311004), "holdout": range(6310100,6310112)}
MODES = ("stock","relief")
LENGTH = 80
HEIGHT = .002


def evidence(packets):
    return len(packets)>=2 and all(min(p["force"])>=.3 and p["gap_mm"]<58 for p in packets[-2:])


def path_for(trial):
    """Small Cartesian translation about the held command, with static preflight."""
    arm = trial.arm
    q = trial.hold.copy()
    m = trial.m
    d = mj.MjData(m)
    d.qpos[:arm.n] = q
    mj.mj_fwdPosition(m,d)
    start = g.tcp(arm,d).copy()
    jp,jr = np.zeros((2,3,m.nv))
    mj.mj_jac(m,d,jp,jr,start,arm.hand)
    jac = np.vstack((jp,.08*jr))[:,:arm.n]
    dq = np.linalg.lstsq(jac,[0,0,HEIGHT,0,0,0],rcond=1e-6)[0]
    d.qpos[:arm.n] = q+dq
    mj.mj_fwdPosition(m,d)
    delta = g.tcp(arm,d)-start
    if np.linalg.norm(delta-[0,0,HEIGHT])>.0002 or np.linalg.norm(jr[:,:arm.n]@dq)>.002:
        return None,"geometry"
    t = np.linspace(0,1,LENGTH+1)
    path = q+np.outer(t*t*(3-2*t),dq)
    vel = np.diff(path,axis=0)/g.DT
    if np.max(np.abs(vel))>.5:
        return None,"speed"
    for points in (path,path[1:]+arm.lead*vel):
        if min(np.min(points-arm.lo),np.min(arm.hi-points))<.005:
            return None,"limit"
    reason,_ = g.preflight(trial,path,float(arm.opening()))
    return (None,reason) if reason else (path,"admitted")


class Trial(g.Trial):
    def measure_grip(self,obs,paths,mode):
        self.relief_enabled = mode=="relief"
        self.saturation = deque(maxlen=20)
        self.relief = dict(status="none",candidate=None,command=None)
        self.offset_path = None
        result = super().measure_grip(obs,paths,"withdraw")
        result["relief"] = self.relief
        return result

    def choose(self,n,q,qd):
        z = self.relief
        if (z["candidate"] is None and self.withdraw["attempt"] is None
                and self.det_carry.first["phase"]=="place" and n-self.abort["step"]>=100
                and self.planned["release"]-n>=100 and len(self.saturation)==20
                and all(self.saturation) and self.arm.opening()<.058
                and len(self.joint_history)==21
                and np.linalg.norm(self.joint_history[-1]-self.joint_history[0])<=.001
                and np.linalg.norm(self.d.qvel[:self.arm.n])<=.25):
            packets = g.recent(self.det_carry,self.trace,n-1,self.abort["step"])
            if evidence(packets):
                path,status = path_for(self)
                z.update(status=status,candidate=dict(step=n,packets=packets[-2:],
                    opening=float(self.arm.opening()),prefix=self.withdraw_prefix.hexdigest()))
                if path is not None and self.relief_enabled:
                    self.offset_path = path
                # Ground truth below is used only by the paired evaluator.
                self.start_xyz = self.d.joint("cube_free").qpos[:3].copy()
                self.start_tcp = g.tcp(self.arm,self.d).copy()
                z.update(max_xy_mm=0.,max_rise_mm=0.,peak_N=0.,start_desk_N=self.last_desk)
        if self.offset_path is not None:
            i = n-z["candidate"]["step"]+1
            if i<=LENGTH:
                path = self.offset_path
                target = path[i]
                velocity = (target-path[i-1])/g.DT
                if i==1:
                    z["command"] = dict(step=n,original=q.tolist(),actual=(target+self.arm.lead*velocity).tolist())
                if i==LENGTH:
                    self.hold = target.copy()
                    self.offset_path = None
                return target,velocity
        return super().choose(n,q,qd)

    def contact_sample(self,phase):
        forces,desk,bad = super().contact_sample(phase)
        self.last_desk = float(desk)
        self.saturation.append(bool(np.min(self.d.ctrl[self.arm.n:])>=1.999))
        z = self.relief
        if z["candidate"] is not None and self.steps<=self.planned["release"]:
            if self.steps==z["candidate"]["step"]:
                z["applied"] = self.d.ctrl[:self.arm.n].tolist()
            diff = 1000*(self.d.joint("cube_free").qpos[:3]-self.start_xyz)
            z["max_xy_mm"] = max(z["max_xy_mm"],float(np.linalg.norm(diff[:2])))
            z["max_rise_mm"] = max(z["max_rise_mm"],float(diff[2]))
            z["peak_N"] = max(z["peak_N"],float(max(forces)))
            if self.steps==z["candidate"]["step"]+LENGTH-1:
                z["tcp_delta_mm"] = (1000*(g.tcp(self.arm,self.d)-self.start_tcp)).tolist()
            if self.steps==self.planned["release"]:
                z["end_desk_N"] = float(desk)
                z["opening_mm"] = 1000*float(self.arm.opening())
        return forces,desk,bad


def simulate(args):
    split,shape,w,h,seed,mass=args
    item=f.vision.Fixture("stop_0",shape,(w,w,h));key="90g_mu1.0"
    model,data=f.live.begin(item,key)
    body=model.geom_bodyid[model.geom("shape").id]
    model.body_inertia[body]*=mass/90;model.body_mass[body]=mass/1000;mj.mj_setConst(model,data)
    with mj.Renderer(model,height=f.vision.PIXELS,width=f.vision.PIXELS) as rr:
        obs,exposures,_=f.live.observe(item,seed,0,"clean",model,data,rr)
    frames,_=f.a.frames_of(obs,exposures,"clean",0)
    _,old=f.a.observe_plan(frames)
    plan,reason=f.fresh(old,frames[old["frame"]])
    if reason!="complete" or plan["frame"]!=0:
        return dict(args=list(args),status="clean_observation_reject",path=None,
                    depth=f.a.sha(frames[old["frame"]]),model=f.s.DIGEST,rule=g.RULE,runs=[],
                    observation_reject=dict(reason=reason,frame=old["frame"]))
    obs.update(candidate=plan["candidate"],observation=f.vision.propose(plan["image"]),depth_sha256=f.a.sha(plan["image"]))
    trial=Trial("so101",item)
    trial.models=f.s.frozen();trial.args=tuple(args[1:]);trial.scene_args=args;trial.rule=g.RULE;trial.loss_channel="mixed"
    arm=f.p.run_arm(trial,obs,physics={key:(mass/1000,1.)},grips=MODES)
    runs=arm["values"].get(key,[])
    for r in runs:
        n=(r["first"] or {}).get("step")
        checkpoints=sorted({g.l.N}|({n} if n else set()))
        r["prefixes"]={str(k):r["prefixes"][k-1] for k in checkpoints}
    return dict(args=list(args),status=arm["status"],path=arm.get("path_hash"),depth=obs["depth_sha256"],
                model=f.s.DIGEST,rule=g.RULE,runs=runs)

def jobs(split):
    return [(split,shape,w,h,seed,mass) for shape in c.ARMS for w,h in SIZES[split] for seed in SEEDS[split] for mass in MASSES]
def shard(task):
    split,shape,i,j,out=task
    w,h=SIZES[split][i]
    rows=[simulate((split,shape,w,h,seed,mass)) for seed in SEEDS[split][j:j+2] for mass in MASSES]
    for row in rows:verify(row)
    p=out/shape/f"{i}-{j:02}.json.xz";tmp=p.with_suffix(".tmp")
    tmp.write_bytes(lzma.compress(c.canonical(rows),preset=4));tmp.replace(p)
    print(split,shape,i,j,"complete",flush=True)
def load(out,split):
    rows=[r for shape in c.ARMS for p in sorted((out/shape).glob("*.xz")) for r in json.loads(lzma.decompress(p.read_bytes()))]
    keys=[tuple(r["args"]) for r in rows]
    assert len(keys)==len(set(keys))==len(jobs(split)) and set(keys)==set(jobs(split))
    for r in rows:verify(r)
    return rows
def collect(split,out,workers):
    tasks=[]
    for shape in c.ARMS:
        (out/shape).mkdir(parents=True,exist_ok=True)
        for i in range(len(SIZES[split])):
            for j in range(0,len(SEEDS[split]),2):
                p=out/shape/f"{i}-{j:02}.json.xz"
                if p.exists():
                    rows=json.loads(lzma.decompress(p.read_bytes()));assert len(rows)==12
                    for r in rows:verify(r)
                    continue
                tasks.append((split,shape,i,j,out))
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as pool:list(pool.map(shard,tasks))

def verify(row):
    if row["model"]!=f.s.DIGEST or row["rule"]!=g.RULE:
        raise ValueError("wrong weights or detector")
    if row["status"]!="admitted":
        if row["runs"] or row["status"] not in ("clean_observation_reject","geometry_reject","overlap_reject","ik_reject"):
            raise ValueError("invalid rejection")
        return
    a,b = row["runs"]
    if not row["path"] or any(a[k]!=b[k] for k in ("mass","inertia","decisions","first","prefixes","forces","boundary","steps","stop")):
        raise ValueError("mismatched lift")
    if a["intervention"]["abort"]!=b["intervention"]["abort"]:
        raise ValueError("different alarms")
    for r in (a,b):
        info = r["intervention"]
        alarm = info["alarm"].copy()
        if alarm["first"]:
            alarm["first"] = {k:x for k,x in alarm["first"].items() if k!="prefix"}
        if v.replay(r["telemetry"],row["args"],g.RULE,info["planned"])!=alarm:
            raise ValueError("alarm replay mismatch")
        if r["mass"]!=row["args"][-1]/1000 or bool(r["contacts_bad"])!=r["collision"]:
            raise ValueError("wrong mass or collision")
        if info["abort"] is not None and r["success"]:
            raise ValueError("abort counted as success")
    x,y = a["relief"],b["relief"]
    if x["command"] is not None or x["candidate"]!=y["candidate"] or x["status"]!=y["status"]:
        raise ValueError("changed intervention prefix")
    if y["status"]!="admitted":
        if a!=b:
            raise ValueError("changed trajectory without intervention")
        return
    q = y["candidate"]
    n = q["step"]
    data = b["intervention"]
    if (data["alarm"]["first"]["phase"]!="place" or n-data["abort"]["step"]<100 or
            data["planned"]["release"]-n<100 or q["opening"]>=.058 or
            x["applied"]!=y["command"]["original"] or y["applied"]!=y["command"]["actual"] or
            not q["prefix"] or y["command"]["step"]!=n or y["command"]["actual"]==y["command"]["original"]):
        raise ValueError("invalid command or timing")
    trace = [p for p in b["telemetry"]["trace"] if p[0]<n]
    packets = g.recent(v.Detector(row["args"],g.RULE),trace,n-1,data["abort"]["step"])
    if not evidence(packets) or packets[-2:]!=q["packets"]:
        raise ValueError("missing causal sensor evidence")
    if [p for p in a["telemetry"]["trace"] if p[0]<n]!=trace:
        raise ValueError("changed prefix telemetry")
    if b["withdrawal"]["attempt"] is not None and b["withdrawal"]["attempt"]<n+LENGTH:
        raise ValueError("overlapping motions")

def summarize(rows):
    groups = {}
    cases = []
    for row in rows:
        verify(row)
        _,shape,w,h,seed,mass = row["args"]
        keys = ("all",shape,str(mass),f"seed_{seed}")
        counts = Counter(n=1)
        if not row["runs"]:
            counts["reject"] += 1
        else:
            a,b = row["runs"]
            counts["abort"] = int(a["intervention"]["abort"] is not None)
            for mode,r in zip(MODES,(a,b)):
                counts[mode+"_success"] = int(r["success"])
                counts[mode+"_collision"] = int(r["collision"])
                counts[mode+"_high"] = int(r["peak"]>2.)
                counts[mode+"_failed_release"] = int(not r["released"])
                counts[mode+"_safe"] = int(v.safe(r))
                counts[mode+"_withdrawal"] = int(r["withdrawal"]["start"] is not None)
            counts["safe_gain"] = int(v.safe(b) and not v.safe(a))
            counts["safe_loss"] = int(v.safe(a) and not v.safe(b))
            counts["release_gain"] = int(not a["released"] and b["released"])
            counts["release_loss"] = int(a["released"] and not b["released"])
            counts["new_collision"] = int(not a["collision"] and b["collision"])
            counts["new_high"] = int(a["peak"]<=2<b["peak"])
            counts["lost_success"] = int(a["success"] and not b["success"])
            z = b["relief"]
            counts["attempt_"+z["status"]] += 1
            if z["command"]:
                counts["moved_object"] = int(max(z["max_xy_mm"],z["max_rise_mm"])>2)
                counts["desk_reduced"] = int(z["end_desk_N"]<a["relief"]["end_desk_N"])
                cases.append(dict(args=row["args"],runs=[dict(relief=r["relief"],safe=v.safe(r),
                    released=r["released"],peak_N=r["peak"],gap_mm=1000*r["gap"],
                    withdrawal=r["withdrawal"]["status"]) for r in (a,b)]))
        for key in keys:
            groups.setdefault(key,Counter()).update(counts)
    blocks = [x for k,x in groups.items() if k.startswith("seed_")]
    ix = np.random.default_rng(631).integers(len(blocks),size=(10000,len(blocks)))
    diff = np.array([x["safe_gain"]-x["safe_loss"] for x in blocks])
    return dict(groups=groups,cases=cases,actual=2*(len(rows)-groups["all"]["reject"]),
        safe_count_delta95=np.quantile(diff[ix].sum(axis=1),[.025,.975]).tolist())

if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=SIZES,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.read is None:
        collect(args.split,args.out,args.workers)
    rows = load(args.read or args.out,args.split)
    f.live.m.write(args.out/"summary.json",summarize(rows))
