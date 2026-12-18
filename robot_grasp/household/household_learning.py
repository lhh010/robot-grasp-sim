"""Train and evaluate depth-only household pose selection with frozen tactile control."""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.clutter.clutter import PREFIXES, axes
from robot_grasp.clutter.clutter_env import Table
from robot_grasp.household.household import SETS
from robot_grasp.core.lab import START, quat
from robot_grasp.vision.rgbd import CAMERA, FOCAL, HEIGHT, WIDTH, Detection, NoDetection
from robot_grasp.vision.vision_env import capture

CLASSES = ("ball", "egg", "bottle", "mug")
GROUPS = dict(train=(.90,.97,1.03), valid=(1.,), test=(.94,1.09))
SEEDS = dict(train=170000, valid=270000, test=370000)


def axial(yaw):
    return (yaw+90)%180-90


def observe(depth):
    """Reproject only above-table measurements in the calibrated pickup zone."""
    if depth.shape != (HEIGHT,WIDTH):
        raise ValueError("unexpected depth size")
    v,u = np.nonzero((depth<.379)&(depth>.29))
    d = depth[v,u]
    x = CAMERA[0]+(u-(WIDTH-1)/2)*d/FOCAL
    y = CAMERA[1]+((HEIGHT-1)/2-v)*d/FOCAL
    keep = (abs(x-START[0])<.102)&(abs(y-START[1])<.082)
    xy = np.c_[x[keep],y[keep]]
    z = CAMERA[2]-d[keep]
    if len(z)<180:
        raise NoDetection("insufficient household foreground")
    val,vec = np.linalg.eigh(np.cov(xy.T))
    uv = xy @ vec[:,::-1]
    size = np.diff(np.percentile(uv,[2,98],axis=0),axis=0)[0]
    area = np.sum((d[keep]/FOCAL)**2)
    zq = np.quantile(z,[.1,.25,.5,.75,.9,.98])
    class_x = np.r_[size*1000, area*1e6, zq*1000,
                    np.std(z)*1000,area/np.prod(size),val[1]/max(val[0],1e-9)]
    yaw = axial(np.degrees(np.arctan2(vec[1,1],vec[0,1])))
    return xy,z,class_x,yaw


def normalized_shape(x):
    """Express lengths and height quantiles as ratios to silhouette length."""
    x=np.asarray(x,float).copy()
    d=np.maximum(x[...,0],1.e-10)
    x[...,1] /= d
    x[...,2] /= d*d
    x[...,3:10] /= d[...,None]
    return x[...,1:]


def classify(x,w):
    if "scale_invariant" in w:
        x=normalized_shape(x)
    z = (x-w["cm"])/w["cs"]
    distances = np.mean((z-w["prototypes"])**2,axis=1)
    cls = int(distances.argmin())
    return cls,float(distances[cls])


def proposals(obs):
    xy,z,cls,yaw = obs
    center = np.median(xy,axis=0)
    # Candidate yaw is the finger-long axis; jaw closing is perpendicular.
    raw = [0.,yaw,yaw-22.5,yaw+22.5,yaw+90.,-40.,40.]
    angles = list(dict.fromkeys(round(axial(a),2) for a in raw if abs(axial(a))<=47.))
    out = []
    for a in angles:
        u,v = axes(a)
        for offset in (0.,-.009,.009):
            for h in (.021,.029):
                p = center+offset*u
                uv = (xy-p) @ np.stack([u,v],axis=1)
                near = (abs(uv[:,0])<.010)
                heights = (z>=h-.012)&(z<=h+.012)
                span = uv[near,1]
                if len(span)<50:
                    continue
                lo,hi = np.quantile(span,[.02,.98])
                side = min(np.mean(span<0),np.mean(span>0))
                coverage = np.mean(heights[near])
                err = abs((lo+hi)/2)
                geom = 3*side+coverage-45*err-10*abs(offset)-.002*abs(a)-20*abs(h-.021)
                pose = np.r_[p,a,h,offset]
                feature = np.r_[cls,hi-lo,err,side,coverage,h,offset,abs(a),
                                np.cos(np.deg2rad(2*(a-yaw))),p-START]
                out.append((pose,feature,float(geom)))
    return out


def pose_row(pose,name):
    x,y,yaw,h,offset = pose
    center = np.array([x,y])-offset*axes(yaw)[0]
    return Detection(name,*center,2*(h-.004),yaw),dict(index=0,offset=float(offset),
                   clearance_mm=80.,frees=0,score=0.,proposal_offset_mm=1000*offset)


def reset_scene(env,i,seed,scale):
    env.setup(seed,"adaptive")
    rng = np.random.default_rng(seed)
    xy = START+rng.uniform([-.046,-.03],[.046,.03])
    yaw = rng.uniform(-39.,39.)
    for j,prefix in enumerate(PREFIXES):
        xyz = [*xy,.020*scale+.002] if i==j else [.27+.17*j,-.43,.025]
        env.d.joint(prefix+"cube_free").qpos[:] = [*xyz,*quat(yaw if i==j else 0.)]
        env.d.joint(prefix+"cube_free").qvel[:] = 0.
    # Separate color from category; no RGB hits the inference path.
    mj.mj_forward(env.m, env.d)
    mj.mj_step(env.m,env.d,nstep=130)
    return xy,yaw


def run(env,i,seed,scale,pose,name,strategy):
    reset_scene(env,i,seed,scale)
    env.order = strategy
    p,c = pose_row(pose,name)
    from robot_grasp.exploration.risk_policy import describe, features, load, predict
    scan = {"forecast":describe(predict(load(),[features(p,c,0.,None)])[0])}
    env.scans.append(scan)
    for _ in env.run_pick([p],c,1,body_index=i):
        pass
    log = env.log[-1]
    e = scan.get("exploration",{})
    return dict(reason=log["reason"], success=log["reason"]=="pass",
                damage=bool(env.broken),peak_N=log["peak_N"],duration=log["duration"],
                touches=len(e.get("cycles",[])),touch_s=e.get("seconds",0.))


def frames(split,n):
    for cls,name in enumerate(CLASSES):
        variant = "mug" if name=="mug" else "bottle"
        i = SETS[variant].index(name)
        for k in range(n):
            scale = GROUPS[split][k%len(GROUPS[split])]
            seed = SEEDS[split]+10000*cls+k
            yield cls,name,variant,i,scale,seed


def collect(split,n,tries,only=None):
    if not 1<=n<10000 or tries<1:
        raise ValueError("invalid dataset size")
    rows = []
    tables = {}
    for cls,name,variant,i,scale,seed in frames(split,n):
        if only is not None and cls != only:
            continue
        if (variant,scale) not in tables:
            tables[variant,scale] = Table(variant,household_scale=scale)
        env = tables[variant,scale]
        xy,yaw = reset_scene(env,i,seed,scale)
        with mj.Renderer(env.m,HEIGHT,WIDTH) as renderer:
            _,depth = capture(renderer,env,seed)
        row = dict(cls=cls,name=name,variant=variant,i=i,scale=scale,seed=seed,
                   oracle=[*xy,0.,.024,0.],body_yaw=yaw)
        try:
            obs = observe(depth)
            opts = proposals(obs)
        except NoDetection:
            opts = []
        row["opts"] = [(p.tolist(),x.tolist(),g) for p,x,g in opts]
        row["image"] = obs[2].tolist() if opts else None
        if split=="train" and opts:
            best = int(np.argmax([g for _,_,g in opts]))
            subset = [best,*np.random.default_rng(seed).choice(
                [j for j in range(len(opts)) if j!=best],
                size=min(tries-1,len(opts)-1),replace=False).tolist()]
            row["trials"] = [(j,run(env,i,seed,scale,opts[j][0],name,"adaptive")) for j in subset]
        rows.append(row)
        print(split,name,scale,seed,len(opts),[r["reason"] for _,r in row.get("trials",[])],flush=True)
    return rows


def fit(rows):
    x = np.array([r["image"] for r in rows if r["opts"]])
    y = np.array([r["cls"] for r in rows if r["opts"]])
    if set(y)!=set(range(len(CLASSES))):
        raise ValueError("missing a training class")
    cm,cs=x.mean(0),x.std(0).clip(.001)
    norms=(x-cm)/cs
    w=dict(cm=cm,cs=cs,prototypes=np.array([norms[y==i].mean(0) for i in range(len(CLASSES))]))
    data=[(r["opts"][j][1],[a["success"],a["damage"]]) for r in rows for j,a in r.get("trials",[])]
    x,y=map(np.asarray,zip(*data))
    mean,std=x.mean(0),x.std(0).clip(1e-5)
    hidden=np.random.default_rng(2026).normal(0,.55,(x.shape[1],32))
    w.update(mean=mean,std=std,hidden=hidden)
    a=basis(x,w)
    w["coef"]=np.linalg.solve(a.T@a+np.eye(a.shape[1])*3.,a.T@y)
    return w


def basis(x,w):
    z=np.clip((np.asarray(x)-w["mean"])/w["std"],-4,4)
    return np.c_[np.ones(len(z)),z,np.tanh(z@w["hidden"])]


def select_pose(opts,w,learned=True):
    if not opts:
        raise NoDetection("no usable grasp proposals")
    geom=np.array([o[2] for o in opts])
    if not learned:
        return int(geom.argmax())
    scores=np.clip(basis([o[1] for o in opts],w)@w["coef"],0,1)
    return int(np.argmax(scores[:,0]-scores[:,1]+.15*geom))


def predict_depth(depth,w):
    """Use a camera depth frame only; keep the grasp class-agnostic if rejected."""
    obs=observe(depth)
    opts=proposals(obs)
    cls,dist=classify(obs[2],w)
    name=CLASSES[cls] if dist<=float(w["threshold"]) else "unknown"
    x,y,yaw,h,offset=opts[select_pose(opts,w)][0]
    return dict(category=name,novelty=dist,position_m=[float(x),float(y),float(h)],
                wrist_yaw_deg=float(yaw),closing_axis_deg=float(axial(yaw+90)),
                offset_mm=float(offset*1000))


def evaluate(rows,w,threshold):
    results = []
    tables = {}
    for row in rows:
        i, seed, scale, variant = [row[k] for k in ("i","seed","scale","variant")]
        if (variant,scale) not in tables:
            tables[variant,scale] = Table(variant,household_scale=scale)
        env = tables[variant,scale]
        opts, name = row["opts"],row["name"]
        r = {k:row[k] for k in ("name","seed","scale","body_yaw")}
        r["arms"] = {"fixed_known":run(env,i,seed,scale,row["oracle"],name,"adaptive")}
        if opts:
            label,dist=classify(row["image"],w)
            pred=CLASSES[label] if dist<=threshold else "unknown"
            r.update(pred=pred, distance=dist)
            learned=select_pose(opts,w)
            for arm,j,strategy in (("geometry_adaptive",select_pose(opts,w,False),"adaptive"),
                                  ("learned_adaptive",learned,"adaptive"),
                                  ("learned_no_explore",learned,"risk")):
                pose=opts[j][0]
                o=run(env,i,seed,scale,pose,pred,strategy)
                r["arms"][arm]={"pose":pose, **o}
        else:
            r["pred"]="not_detected"
            for arm in ("geometry_adaptive","learned_adaptive","learned_no_explore"):
                r["arms"][arm]=dict(reason="not_detected",success=False,damage=False,touches=0)
        results.append(r)
        print("test",name,r["pred"],[a["reason"] for a in r["arms"].values()],flush=True)
    return results


def summary(rows):
    by_arm = {}
    for name in rows[0]["arms"]:
        arms=[r["arms"][name] for r in rows]
        by_arm[name]=dict(success=sum(a["success"] for a in arms),
                          damage=sum(a["damage"] for a in arms),
                          touches=sum(a["touches"] for a in arms),
                          reasons=dict(Counter(a["reason"] for a in arms)))
    reference=np.array([r["arms"]["geometry_adaptive"]["success"] for r in rows],int)
    rng=np.random.default_rng(83)
    draws=rng.integers(len(rows),size=(4000,len(rows)))
    for arm,stats in by_arm.items():
        v=np.array([r["arms"][arm]["success"] for r in rows],int)-reference
        stats["wins_vs_geometry"]=int(np.sum(v>0))
        stats["losses_vs_geometry"]=int(np.sum(v<0))
        stats["delta_ci95_pp"]=np.round(100*np.quantile(v[draws].mean(1),[.025,.975]),1).tolist()
    return dict(n=len(rows),classification=sum(r["name"]==r["pred"] for r in rows),
                rejected=sum(r["pred"] in ("unknown","not_detected") for r in rows),by_arm=by_arm)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=int,default=10,help="training scenes per class")
    p.add_argument("--valid",type=int,default=4)
    p.add_argument("--test",type=int,default=8)
    p.add_argument("--tries",type=int,default=6)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    if min(a.train,a.valid,a.test,a.tries,a.workers)<1:
        p.error("counts must be positive")
    a.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=get_context("spawn")) as pool:
        sets={}
        for split,n in (("train",a.train),("valid",a.valid),("test",a.test)):
            jobs=[pool.submit(collect,split,n,a.tries,cls) for cls in range(len(CLASSES))]
            sets[split]=[row for job in jobs for row in job.result()]
        train,valid,test=(sets[x] for x in ("train","valid","test"))
        (a.out/"fit_data.json").write_text(json.dumps({"train":train,"valid":valid})+"\n",encoding="utf-8")
        w=fit(train)
        distances=[classify(r["image"],w)[1] for r in valid if r["opts"]]
        threshold=max(.18,2*float(np.quantile(distances,.95))) if distances else .18
        np.savez(a.out/"household_model.npz",**w,threshold=threshold,classes=CLASSES)
        jobs=[pool.submit(evaluate,[r for r in test if r["cls"]==cls],w,threshold) for cls in range(len(CLASSES))]
        results=[row for job in jobs for row in job.result()]
    out=dict(summary=summary(results),threshold=threshold,
             sizes={s:list(v) for s,v in GROUPS.items()},train_scenes=len(train),
             train_rollouts=sum(len(r.get("trials",[])) for r in train),
             valid_scenes=len(valid),results=results)
    (a.out/"results.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out["summary"],indent=2))


if __name__=="__main__":
    main()
