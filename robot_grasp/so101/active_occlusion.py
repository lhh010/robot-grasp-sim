"""Equal-view-budget target-specific static RGB-D corridor pilot."""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path
import zlib

import mujoco as mj
import numpy as np

ROOT=Path("experiments/active_occlusion")
CENTER=np.array([.39,-.12])
PIXELS=160
FOV=52.
FOCAL=PIXELS/(2*np.tan(np.deg2rad(FOV/2)))
PRINCIPAL=(PIXELS-1)/2
SEEDS={"dev":range(9971000,9971003),"holdout":range(9972000,9972012)}
ITEMS={"dev":(("box",34,42,36),("cylinder",40,40,43)),
       "holdout":(("box",30,44,39),("box",38,46,48),("box",44,32,34),
                  ("cylinder",36,36,47),("cylinder",45,45,38))}
LAYOUTS=("clear","left","right","blocked","lookalike")
VIEWS=("front","plus","minus")
MODES=("first","fixed","selected")
MAX_OPEN=.064


def jobs(split):
    return [(split,shape,w,l,h,seed,layout) for seed in SEEDS[split]
            for shape,w,l,h in ITEMS[split] for layout in LAYOUTS]


def camera(view):
    offset={"front":(0.,-.18,.23),"plus":(.18,-.09,.23),"minus":(-.18,-.09,.23)}[view]
    pos=np.array([*CENTER,0.])+offset
    z=pos-np.array([*CENTER,.025])
    z/=np.linalg.norm(z)
    x=np.cross([0.,1.,0.],z)
    x/=np.linalg.norm(x)
    return pos,np.stack((x,np.cross(z,x),z),axis=1)


def bench(job):
    _,shape,w,l,h,seed,layout=job
    rng=np.random.default_rng([997,seed,w,l,h])
    target=CENTER+rng.uniform(-.003,.003,2)
    w,l,h=np.array([w,l,h])/1000.
    obstacles=[]
    def box(name,xy,sz,color):
        # sz gives full dimensions, bottom on the table.
        xy=np.asarray(xy);sz=np.asarray(sz)
        center=np.array([*xy,sz[2]/2])
        obstacles.append(dict(name=name,lo=(center-sz/2).tolist(),hi=(center+sz/2).tolist()))
        return f'<geom name="{name}" type="box" pos="{" ".join(map(str,center))}" size="{" ".join(map(str,sz/2))}" rgba="{color}"/>'
    geoms=[]
    gray=".36 .39 .42 1"
    if layout in ("left","right"):
        sign=-1 if layout=="left" else 1
        geoms.append(box("wall",target+np.array([sign*.020,-.035]),(.050,.010,.085),gray))
    elif layout=="blocked":
        for i,off in enumerate(((-.033,0),(.033,0),(0,-.033),(0,.033))):
            sz=(.010,.076,.105) if i<2 else (.076,.010,.105)
            geoms.append(box("wall"+str(i),target+off,sz,gray))
    elif layout=="lookalike":
        for i,off in enumerate(((-.037,0),(.037,0),(0,-.037))):
            sz=(.012,.090,.113) if i<2 else (.090,.012,.113)
            geoms.append(box("wall"+str(i),target+off,sz,gray))
    # Same body color distractor; no requested-instance red cue.
    distractor=target+np.array([.076,.010])
    geoms.append(box("distractor",distractor,(w,l,h),".08 .8 .12 1"))
    size=f"{w/2} {l/2} {h/2}" if shape=="box" else f"{w/2} {h/2}"
    geoms.append(f'<geom name="target" type="{shape}" pos="{target[0]} {target[1]} {h/2}" size="{size}" rgba=".08 .8 .12 1"/>')
    geoms.append(f'<geom name="marker" type="box" pos="{target[0]} {target[1]} {h+.0005}" size=".006 .006 .0005" rgba=".85 .045 .04 1" contype="0" conaffinity="0"/>')
    cameras=[]
    for view in VIEWS:
        pos,rot=camera(view)
        quat=np.empty(4)
        mj.mju_mat2Quat(quat,rot.ravel())
        cameras.append(f'<camera name="{view}" pos="{" ".join(map(str,pos))}" quat="{" ".join(map(str,quat))}" fovy="{FOV}"/>')
    model=mj.MjModel.from_xml_string(f'''<mujoco>
        <visual><global offwidth="{PIXELS}" offheight="{PIXELS}"/></visual>
        <worldbody><light pos="{CENTER[0]} {CENTER[1]} .6" diffuse="1 1 1" ambient=".35 .35 .35"/>
        <geom name="table" type="box" pos="{CENTER[0]} {CENTER[1]} -.02" size=".25 .25 .02" rgba=".56 .54 .50 1"/>
        {"".join(cameras)}{"".join(geoms)}</worldbody></mujoco>''')
    return model,dict(center=target.tolist(),half=[w/2,l/2],top=h,obstacles=obstacles)


def encode(x):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(x).tobytes(),6)).decode()


def decode(data,dtype,shape):
    return np.frombuffer(zlib.decompress(base64.b64decode(data)),dtype=dtype).reshape(shape)


def capture(job):
    m,truth=bench(job)
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    time=d.time
    frames={}
    with mj.Renderer(m,height=PIXELS,width=PIXELS) as renderer:
        for k in VIEWS:
            renderer.update_scene(d,camera=k)
            im=renderer.render().astype(np.uint8,copy=True)
            renderer.enable_depth_rendering()
            dep=renderer.render().copy()
            renderer.disable_depth_rendering()
            dep=np.where(np.isfinite(dep)&(dep>0)&(dep<6.5535),np.round(dep*10000),0).astype("<u2")
            frames[k]=dict(rgb=encode(im),depth=encode(dep))
    if d.time!=time:
        raise RuntimeError("render advanced scene")
    return dict(job=job,truth=truth,frames=frames)


def observations(frame,view):
    rgb=decode(frame["rgb"],"u1",(PIXELS,PIXELS,3)).astype(float)
    depth=decode(frame["depth"],"<u2",(PIXELS,PIXELS)).astype(float)/10000
    pos,rot=camera(view)
    u,vr=np.meshgrid((np.arange(PIXELS)-PRINCIPAL)/FOCAL,(PRINCIPAL-np.arange(PIXELS))/FOCAL)
    world=np.stack((u*depth,vr*depth,-depth),axis=-1)@rot.T+pos
    red=(rgb[...,0]>65)&(rgb[...,0]>1.55*rgb[...,1])&(rgb[...,0]>1.55*rgb[...,2])
    green=(rgb[...,1]>65)&(rgb[...,1]>1.45*rgb[...,0])&(rgb[...,1]>1.45*rgb[...,2])
    return dict(depth=depth,world=world,red=red,green=green,pos=pos,rot=rot)


def choose_side(obs):
    world=obs["world"]
    xy=world[...,:2]-CENTER
    mask=(obs["depth"]>0)&(~obs["red"])&(~obs["green"])&(world[...,2]>.045)&(np.linalg.norm(xy,axis=-1)<.095)
    x=xy[...,0][mask]
    return "minus" if len(x)>=10 and np.median(x)>0 else "plus"


def estimate(obs):
    centers=[]
    for z in obs:
        pts=z["world"][z["red"]&(z["depth"]>0)]
        if len(pts)>=6:
            c=np.median(pts,axis=0)
            if np.linalg.norm(c[:2]-CENTER)<=.012:
                centers.append(c)
    if not centers:
        return None
    if np.max(np.linalg.norm(np.array(centers)-centers[0],axis=1))>.004:
        return None
    marker=np.median(centers,axis=0)
    center=marker[:2]
    top=marker[2]-.001
    if not .02<top<.065:
        return None
    cloud=[]
    for z in obs:
        world=z["world"]
        mask=z["green"]&(z["depth"]>0)&(np.abs(world[...,2]-top)<.0025)&(np.linalg.norm(world[...,:2]-center,axis=-1)<.039)
        cloud.append(world[mask,:2])
    pts=np.concatenate(cloud)
    if len(pts)<50:
        return None
    lo,hi=(pts-center).min(0),(pts-center).max(0)
    if np.any(lo>-.010) or np.any(hi<.010) or np.any(np.abs(lo+hi)>.004):
        return None
    half=np.maximum(-lo,hi)+.0015
    if np.any(half<.012) or np.any(half>.030):
        return None
    return center,top,half


def volumes(center,top,half,axis):
    out=[]
    for sign in (-1,1):
        xy=np.array(center).copy()
        xy[axis]+=sign*(half[axis]+.008)
        rad=np.array([.008,.008]);rad[axis]=.003
        out.append((np.r_[xy-rad,top+.004],np.r_[xy+rad,top+.028]))
    return out


def probes(boxes):
    return np.concatenate([np.array(np.meshgrid(np.linspace(lo[0],hi[0],3),
        np.linspace(lo[1],hi[1],3),np.linspace(lo[2],hi[2],4),indexing="ij")).reshape(3,-1).T for lo,hi in boxes])


def free_witness(points,obs):
    known=np.zeros(len(points),dtype=bool)
    for view in obs:
        local=(points-view["pos"])@view["rot"]
        d=-local[:,2]
        u=np.rint(local[:,0]/np.maximum(d,1e-9)*FOCAL+PRINCIPAL).astype(int)
        vr=np.rint(-local[:,1]/np.maximum(d,1e-9)*FOCAL+PRINCIPAL).astype(int)
        valid=(d>0)&(u>=0)&(u<PIXELS)&(vr>=0)&(vr<PIXELS)
        ix=np.where(valid)[0]
        read=view["depth"][vr[ix],u[ix]]
        known[ix]|=(read>0)&(d[ix]+.002<read)
    return bool(known.all()),int(known.sum())


def propose(obs):
    fit=estimate(obs)
    if fit is None:
        return dict(candidate=None,reason="identity_or_extent")
    center,top,half=fit
    for axis in np.argsort(half):
        if 2*half[axis]+.004>MAX_OPEN:
            continue
        ok,n=free_witness(probes(volumes(center,top,half,int(axis))),obs)
        if ok:
            return dict(candidate=dict(center=center.tolist(),top=float(top),half=half.tolist(),axis=int(axis),witness=n),reason="candidate")
    return dict(candidate=None,reason="corridor")


def overlaps(a,b):
    return bool(np.all(np.asarray(a[0])<=np.asarray(b[1])) and np.all(np.asarray(b[0])<=np.asarray(a[1])))


def score(candidate,truth):
    if candidate is None:
        return dict(admit=False,correct=False,wrong=False,unsafe=False,center_error=None)
    error=float(np.linalg.norm(np.array(candidate["center"])-truth["center"]))
    wrong=error>.003
    axis=candidate["axis"]
    adequate=candidate["half"][axis]>=truth["half"][axis] and 2*candidate["half"][axis]+.004<=MAX_OPEN
    top=abs(candidate["top"]-truth["top"])<=.003
    # Offline continuous AABB overlap, deliberately stricter than sampled witness.
    clear=all(not overlaps(box,(x["lo"],x["hi"])) for box in volumes(candidate["center"],candidate["top"],candidate["half"],axis) for x in truth["obstacles"])
    unsafe=not(adequate and top and clear)
    return dict(admit=True,correct=not wrong and not unsafe,wrong=wrong,unsafe=unsafe,center_error=error)


def evaluate(row):
    front=observations(row["frames"]["front"],"front")
    primary=propose([front])
    side=choose_side(front)
    out=dict(job=row["job"],side=side,arms={})
    for mode in MODES:
        view=None
        proposal=primary
        if primary["candidate"] is None and mode!="first":
            view="plus" if mode=="fixed" else side
            proposal=propose([front,observations(row["frames"][view],view)])
        out["arms"][mode]=dict(view=view,views=1+int(view is not None),**proposal,**score(proposal["candidate"],row["truth"]))
    return out


def summarize(cases):
    return {k:dict(n=len(cases),admit=sum(x["arms"][k]["admit"] for x in cases),
                   correct=sum(x["arms"][k]["correct"] for x in cases),
                   wrong=sum(x["arms"][k]["wrong"] for x in cases),
                   unsafe=sum(x["arms"][k]["unsafe"] for x in cases),
                   abstain=sum(not x["arms"][k]["admit"] for x in cases),
                   views=sum(x["arms"][k]["views"] for x in cases)) for k in MODES}


def analyze(rows,split):
    if [tuple(x["job"]) for x in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases=[evaluate(x) for x in rows]
    groups={k:summarize([x for x in cases if x["job"][-1]==k]) for k in LAYOUTS}
    z=groups["all"]=summarize(cases)
    equal=all(x["arms"]["fixed"]["views"]==x["arms"]["selected"]["views"] for x in cases)
    rescue=sum(x["arms"]["selected"]["correct"] and not x["arms"]["fixed"]["correct"] for x in cases)
    regress=sum(x["arms"]["fixed"]["correct"] and not x["arms"]["selected"]["correct"] for x in cases)
    passed=(equal and all(not(z[k]["wrong"] or z[k]["unsafe"]) for k in MODES)
        and z["selected"]["correct"]>=z["fixed"]["correct"]+3
        and not any(groups[k]["selected"]["admit"] for k in ("blocked","lookalike"))
        and groups["clear"]["selected"]["correct"]>=groups["clear"]["selected"]["n"]/2)
    return dict(cases=cases,groups=groups,equal=equal,rescue=rescue,regress=regress,passed=passed)


def collect(task):
    path,items=task
    rows=[capture(x) for x in items]
    path.write_bytes(lzma.compress(json.dumps(rows,separators=(",",":"),allow_nan=False).encode(),preset=3))


def manifest(root):
    files=[Path(__file__),root/"PROTOCOL.md",root/"smoke.json",root/"smoke-raw.xz",*sorted((root/"dev").glob("*.xz")),root/"dev/summary.json"]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def check_dev(root):
    if not json.loads((root/"dev/summary.json").read_text())["passed"]:
        raise ValueError("development gate failed")
    if manifest(root)!=json.loads((root/"frozen.json").read_text()):
        raise ValueError("frozen drift")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("smoke","collect","verify"))
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--split",choices=tuple(SEEDS),default="dev")
    parser.add_argument("--workers",type=int,default=4)
    opt=parser.parse_args()
    if opt.split=="holdout":
        check_dev(opt.root)
    if opt.action=="smoke":
        rows=[capture(("dev","box",34,42,36,9979000,k)) for k in LAYOUTS]
        with (opt.root/"smoke-raw.xz").open("xb") as f:
            f.write(lzma.compress(json.dumps(rows,allow_nan=False).encode(),preset=3))
        results=[evaluate(z) for z in rows]
        with (opt.root/"smoke.json").open("x") as f:
            json.dump(results,f,indent=2,allow_nan=False)
        print(json.dumps(results,indent=2))
        return
    out=opt.root/opt.split
    if opt.action=="collect":
        out.mkdir(exist_ok=False,parents=True)
        cohort=jobs(opt.split)
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(collect,[(out/f"{i:03}.xz",cohort[i:i+4]) for i in range(0,len(cohort),4)]))
    rows=[z for p in sorted(out.glob("[0-9]*.xz")) for z in json.loads(lzma.decompress(p.read_bytes()))]
    result=json.loads(json.dumps(analyze(rows,opt.split),allow_nan=False))
    if opt.action=="verify":
        if result!=json.loads((out/"summary.json").read_text()):
            raise ValueError("replay drift")
    else:
        with (out/"summary.json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
        if opt.split=="dev" and result["passed"]:
            (opt.root/"frozen.json").write_text(json.dumps(manifest(opt.root),indent=2))
    print(json.dumps({k:result[k] for k in ("groups","equal","rescue","regress","passed")},indent=2))


if __name__=="__main__":
    main()
