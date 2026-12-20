"""Known tabletop box clearance from calibrated depth, with a simulator oracle comparator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from itertools import product

import mujoco as mj
import numpy as np

from robot_grasp.so101 import mug_wrist_clearance as wrist

base = wrist.base
vision = base.vision
CELL = .00165
ROI = .065
COVERAGE = .045
PAD = .00055
INDEPENDENT_MARGIN = .002
CAMERA_NAMES = (vision.CAMERA,vision.VIEW)


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    upper: float
    hx: float
    hy: float
    yaw: float


def components(xy):
    """Connected cells in a projected 2-D surface map, no simulator labels."""
    cells = np.floor(xy/CELL).astype(int)
    keys, inverse = np.unique(cells,axis=0,return_inverse=True)
    remaining = {tuple(k):i for i,k in enumerate(keys)}
    vectors = [p for p in product((-1,0,1),repeat=2) if p!=(0,0)]
    group = np.empty(len(keys),dtype=int)
    j = 0
    while remaining:
        p,i = remaining.popitem()
        edges = [p]
        group[i] = j
        for x,y in edges:
            for u,v in vectors:
                k=(x+u,y+v)
                i=remaining.pop(k,None)
                if i is not None:
                    group[i]=j
                    edges.append(k)
        j+=1
    for k in range(j):
        yield group[inverse]==k


def fit_top(points):
    """Fit a padded minimum-area rectangle to a dense horizontal box top."""
    zmax = float(np.quantile(points[:,2],.99))
    top = points[np.abs(points[:,2]-zmax)<.00035,:2]
    if len(top)<32 or len(top)<.40*len(points):
        return None
    centroid=top.mean(axis=0)
    centered=top-centroid
    angles = np.deg2rad(np.arange(0.,90.,.5))
    rot=np.stack((np.stack((np.cos(angles),np.sin(angles)),axis=-1),
                  np.stack((-np.sin(angles),np.cos(angles)),axis=-1)),axis=-1)
    p=centered@rot
    lo,hi=p.min(axis=1),p.max(axis=1)
    size=hi-lo
    i=int(np.argmin(np.prod(size,axis=1)))
    if min(size[i])<.004 or max(size[i])>.028 or not .010<zmax<.050:
        return None
    # A filled rectangle is expected; a ring/line of surviving points is not sufficient.
    q=p[i]
    tile=np.clip(((q-lo[i])/size[i]*5).astype(int),0,4)
    if len(np.unique(tile,axis=0))<21:
        return None
    xy = centroid + rot[i]@((lo[i]+hi[i])/2)
    return Box(*map(float,xy),zmax+PAD,*map(float,size[i]/2+PAD),float(angles[i]))


def one_view(world, center, heading, camera_pos, camera_mat, fov):
    """Return a single box or a classified empty/unknown observation."""
    focal=vision.PIXELS/(2*np.tan(np.deg2rad(fov/2)))
    rect = np.asarray(center)+np.array(list(product((-COVERAGE,COVERAGE),repeat=2)))
    # Require coverage of a local 90 mm square at grasp-neighbor heights.
    for h in (0., .045):
        local = (np.c_[rect,np.full(4,h)]-camera_pos)@camera_mat
        if np.any(local[:,2]>=0) or np.any(np.abs(focal*local[:,:2]/local[:,2:])>vision.PIXELS/2-2):
            return "unknown_fov",None
    rel=world[...,:2]-center
    roi=np.max(np.abs(rel),axis=-1)<=ROI
    if np.count_nonzero(~np.isfinite(world[...,2]))>.04*world.shape[0]*world.shape[1]:
        return "unknown_missing_depth",None
    valid=roi&(world[...,2]>.008)&(world[...,2]<.055)
    if valid[:2].any() or valid[-2:].any() or valid[:,:2].any() or valid[:,-2:].any():
        return "unknown_image_edge",None
    points=world[valid]
    if len(points)<100:
        return "unknown_no_target",None
    heading=np.deg2rad(heading)
    radial=np.array([np.cos(heading),np.sin(heading)])
    tangent=np.array([-radial[1],radial[0]])
    objects=[]
    target_count=0
    fragments=0
    for mask in components(points[:,:2]):
        pts=points[mask]
        delta=pts[:,:2]-center
        rr=np.linalg.norm(delta,axis=1)
        if min(rr)<.0235 or (max(rr)<.0365 and
                   np.all(delta@radial>0) and np.all(np.abs(delta@tangent)<.010)):
            target_count+=len(pts)
            continue
        if len(pts)<10:
            continue
        b=fit_top(pts)
        if b is None or len(pts)<42 or np.max(np.abs(delta))>ROI-.002:
            fragments+=1
        else:
            objects.append(b)
    if target_count<100:
        return "unknown_no_target",None
    if fragments or len(objects)>1:
        return "unknown_components",None
    return ("empty",None) if not objects else ("box",objects[0])


def corners(b):
    d=np.array(list(product((-b.hx,b.hx),(-b.hy,b.hy))))
    c,s=np.cos(b.yaw),np.sin(b.yaw)
    return d @ np.array([[c,s],[-s,c]]) + [b.x,b.y]


def fuse_obstacle(primary,secondary):
    p,a=primary
    q,b=secondary
    if p==q=="empty":
        return "empty",None
    if p!=q or p!="box":
        return "unknown_disagreement",None
    corner_dist=np.linalg.norm(corners(a)[:,None,:]-corners(b)[None,:,:],axis=-1)
    if max(corner_dist.min(axis=0).max(),corner_dist.min(axis=1).max(),abs(a.upper-b.upper))>INDEPENDENT_MARGIN:
        return "unknown_fit_disagreement",None
    # Use overhead rectangle; oblique view is a consistency check, not ground truth.
    return "box",a


def get_views(e,renderer):
    out=[]
    for name in CAMERA_NAMES:
        _,world=vision.render(e,renderer,name)
        i=e.m.camera(name).id
        out.append((world,e.d.cam_xpos[i].copy(),e.d.cam_xmat[i].reshape(3,3).copy(),float(e.m.cam_fovy[i])))
    return out


def observe_pose_and_box(e,renderer,c,seed,blank=False):
    record=vision.run_case(e,renderer,c,seed)
    estimate,why=base.estimate_for("fused",record)
    if estimate is None:
        return estimate,why,None,None
    poses=[]
    for i,(world,pos,mat,fov) in enumerate(get_views(e,renderer)):
        if blank:
            # Synthetic fault injection affects only obstacle observation; the cup pose is still known.
            xy=world[...,:2]-[estimate.x_m,estimate.y_m]
            world[(i==1)&(np.linalg.norm(xy,axis=-1)>.028)] = np.nan
        poses.append(one_view(world,np.array([estimate.x_m,estimate.y_m]),estimate.yaw_deg,pos,mat,fov))
    return estimate,None,poses,fuse_obstacle(*poses)


def estimated_fixture(box,estimate):
    """Create a separate scratch model from the optical fit, never copy truth box data."""
    probe=vision.case("vision_scratch",neighbor=(0.,.044,box.hx,box.hy,box.upper/2))
    env=wrist.make_scene(probe)
    env.reset(0)  # fixed robot home; scratch mug geometry is excluded from clearance
    j=env.m.body("neighbor").mocapid[0]
    env.d.mocap_pos[j]=[box.x,box.y,box.upper/2]
    env.d.mocap_quat[j]=[np.cos(box.yaw/2),0.,0.,np.sin(box.yaw/2)]
    mj.mj_forward(env.m,env.d)
    env.visual,env.estimate=True,estimate
    return env

DEV = (5420300,5420301,5420302,5420303)
HOLDOUT = tuple(range(5450300,5450312))
CASES = wrist.CASES + (
    vision.case("near_variant",neighbor=(-78,.041,.006,.006,.016)),
    vision.case("tall_variant",neighbor=(78,.047,.011,.004,.0195)),
    vision.case("lost_obstacle_view",neighbor=(68,.046,.007,.005,.018)),
)


def evaluate(job, weights):
    c,seed=job
    e=wrist.make_scene(c)
    with mj.Renderer(e.m,vision.PIXELS,vision.PIXELS) as renderer:
        estimate,why,views,opt=observe_pose_and_box(e,renderer,c,seed,blank=c.name=="lost_obstacle_view")
    gap=e.initial_gap_mm()
    result=dict(seed=seed, case=c.name,initial_gap_mm=gap)
    if gap is not None and gap<0:
        return dict(result,status="invalid initial geometry")
    if estimate is None:
        return dict(result,status="cup abstention",why=why)
    status,box=opt
    e.visual,e.estimate=True,estimate
    action=base.infer(base.context(base.TARGET,"mug",*e.pick_pose()),weights,"adapt_15")

    # Optical selection is complete before querying the oracle. The real scene's
    # obstacle is used only in comparator/evaluation, not this ranking.
    optical_scores = {}
    optical_paths = {}
    if status=="empty":
        optical_delta = 0.
    elif status=="box":
        optical_scores,optical_paths = wrist.analyze(estimated_fixture(box,estimate),action)
        optical_delta=wrist.select({a:r["minimum"] for a,r in optical_scores.items()})
    else:
        optical_delta = None
    truth_scores,truth_paths = wrist.analyze(e,action)
    truth_delta=wrist.select({a:r["minimum"] for a,r in truth_scores.items()})
    stock=wrist.trial(e,c,seed,estimate,action,"stock",0.,truth_paths.get(0.))
    oracle=stock.copy() if truth_delta==0. else wrist.trial(e,c,seed,estimate,action,"oracle",truth_delta,truth_paths.get(truth_delta))
    oracle["mode"]="oracle"
    if optical_delta==0.:
        optical=stock.copy()
    elif optical_delta is not None and optical_delta==truth_delta:
        # Identical wrist/action/pose in the same physical scene. Scratch box
        # states do not enter IK, so identical joint arrays permit exact reuse.
        op,tp=optical_paths[optical_delta],truth_paths[truth_delta]
        same=len(op)==len(tp) and all(an==bn and np.array_equal(a,b) for (an,a),(bn,b) in zip(op,tp))
        optical=oracle.copy() if same else wrist.trial(e,c,seed,estimate,action,"optical",optical_delta,op)
    else:
        optical=wrist.trial(e,c,seed,estimate,action,"optical",optical_delta,optical_paths.get(optical_delta))
    optical["mode"]="optical"
    if not optical["attempted"] and status not in ("empty","box"):
        optical["reason"]=status

    # Evaluation-only geometry residuals. Read fixture truth after choosing wrist angle.
    truth=None
    if e.neighbor:
        i=next(iter(e.neighbor))
        s=e.m.geom_size[i]
        p=e.d.mocap_pos[0]
        q=e.d.mocap_quat[0]
        truth=Box(float(p[0]),float(p[1]),float(p[2]+s[2]),float(s[0]),float(s[1]),
                  float(2*np.arctan2(q[3],q[0])))
    return dict(result,status="evaluated",optical_status=status,view_status=[v[0] for v in views],
                estimated_box=asdict(box) if box else None,truth_box=asdict(truth) if truth else None,
                cup=asdict(estimate),action=action.tolist(),optical_scores=optical_scores,
                truth_scores=truth_scores,stock=stock,oracle=oracle,optical=optical)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("development","holdout"))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--workers",default=3,type=int,choices=range(1,5))
    a=p.parse_args()
    with np.load(base.OUT/"actors.npz",allow_pickle=False) as f:
        run=partial(evaluate,weights=dict(f))
    seeds=DEV if a.split=="development" else HOLDOUT
    jobs=[(c,seed) for c in CASES for seed in seeds]
    if a.workers==1:
        outputs=list(map(run,jobs))
    else:
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            outputs=list(pool.map(run,jobs))
    a.out.mkdir(parents=True,exist_ok=True)
    for i in range(0,len(outputs),6):
        base.write_json(a.out/f"{a.split}_{i//6+1:02}.json",outputs[i:i+6])
    base.write_json(a.out/f"{a.split}_protocol.json",dict(seeds=list(seeds),cases=[asdict(c) for c in CASES],
        cell_m=CELL,roi_m=ROI,coverage_m=COVERAGE,padding_m=PAD,agreement_limit_m=INDEPENDENT_MARGIN,
        clearance_mm=wrist.MIN_MM,candidates_deg=wrist.CANDIDATES,
        fault="opaque missing off-cup depth in second obstacle view only; shared cup estimate remains intact"))

if __name__=="__main__":
    main()
