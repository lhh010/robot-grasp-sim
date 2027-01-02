"""Do top and low RGB-D views distinguish a recessed pad from direct support?"""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import target_order as base

ROOT = Path("experiments/support_edge")
ITEMS = {"dev": [(32,36,40,5),(36,34,42,7)],
         "holdout": [(30,34,39,4),(32,38,41,6),(34,36,42,8),(36,32,43,5),(38,38,44,7)]}
SEEDS = {"dev":range(10001000,10001004),"holdout":range(10002000,10002012)}
X = base.BAYS[1]+.032
N = base.N
vision = base.vision


def jobs(split):
    return [(seed,*dims,screen,pad) for seed in SEEDS[split] for dims in ITEMS[split]
            for screen in (False,True) for pad in (False,True)]


def camera(view):
    if view=="top":
        return base.camera("top")
    if view!="low":
        raise ValueError(view)
    return np.array([X,-.18,.03]),np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])


def capture(job):
    seed,w,l,h,t,screen,pad = job
    x,y = np.random.default_rng([seed,w,l,h,t]).uniform(-.001,.001,2)
    x += X
    w,l,h,t = np.array([w,l,h,t])/1000
    z = t if pad else 0.
    xml = []

    def box(center,half,color=".4 .4 .4"):
        xml.append(f'<geom type="box" pos="{" ".join(map(str,center))}" '
                   f'size="{" ".join(map(str,half))}" rgba="{color} 1"/>')

    box([X,0,-.005],[.032,.08,.005])
    box([x,y,(h+z)/2],[w/2,l/2,(h-z)/2],".08 .80 .12")
    box([x,y,h+.0005],[.006,.006,.0005],".90 .04 .04")
    if pad:
        box([x,y,t/2],[w/2-.005,l/2-.005,t/2])
    if screen:
        box([x,y-.043,.009],[.032,.004,.009])
    for key in ("top","low"):
        pos,rot = camera(key)
        q = np.empty(4)
        mj.mju_mat2Quat(q,rot.ravel())
        xml.append(f'<camera name="{key}" pos="{" ".join(map(str,pos))}" '
                   f'quat="{" ".join(map(str,q))}" fovy="{vision.FOV}"/>')
    model = mj.MjModel.from_xml_string('<mujoco><worldbody><light pos=".1 -.1 .5" '
        'ambient=".4 .4 .4"/>'+"".join(xml)+'</worldbody></mujoco>')
    data = mj.MjData(model)
    mj.mj_forward(model,data)
    frames = {}
    with mj.Renderer(model,height=N,width=N) as renderer:
        for key in ("top","low"):
            renderer.update_scene(data,camera=key)
            rgb = vision.encode(renderer.render())
            renderer.enable_depth_rendering()
            dep = renderer.render()
            frames[key] = [rgb,vision.encode(np.where((dep>0)&(dep<6.55),
                           np.rint(dep*10000),0).astype("<u2"))]
            renderer.disable_depth_rendering()
    return dict(job=list(job),frames=frames,xyz=[float(x),float(y),float(z)])


def low_cloud(frame):
    rgb = vision.decode(frame[0],"u1",(N,N,3)).astype(float)
    depth = vision.decode(frame[1],"<u2",(N,N)).astype(float)/10000
    r,g,b = rgb.transpose(2,0,1)
    valid = (depth>0) & (g>65) & (g>1.45*r) & (g>1.45*b)
    v,u = np.where(valid)
    d = depth[v,u]
    x = (u-vision.PRINCIPAL)*d/vision.FOCAL
    y = (vision.PRINCIPAL-v)*d/vision.FOCAL
    pos,rot = camera("low")
    return u,np.column_stack([x,y,-d])@rot.T+pos


def columns(frame,c):
    u,world = low_cloud(frame)
    x,y = c["center"]
    mask = ((abs(world[:,0]-x)<=.008) & (abs(world[:,1]-(y-c["half"][1]))<=.005)
            & (world[:,2]>=.0002) & (world[:,2]<=.0025))
    return len(np.unique(u[mask]))


def decide(frames):
    c = base.fit(base.observe(frames["top"],"top"),base.BAYS[1])
    ok = c is not None and c["margin"]>=.003 and c["top"]<=.046
    count = columns(frames["low"],c) if ok else None
    return dict(candidate=c,top=ok,reject=False,edge=ok and count>=6,columns=count)


def stats(cases):
    out = {}
    for key in ("top","reject","edge"):
        out[key] = dict(correct=sum(x[key] and not x["job"][-1] for x in cases),
                        wrong=sum(x[key] and x["job"][-1] for x in cases),
                        reject=sum(not x[key] for x in cases),
                        retry=sum(key=="edge" and x["columns"] is not None for x in cases))
    out["avoided"] = out["top"]["wrong"]-out["edge"]["wrong"]
    out["lost"] = out["top"]["correct"]-out["edge"]["correct"]
    return out


def analyze(rows,split):
    if [tuple(row["job"]) for row in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases = [dict(job=r["job"],**decide(r["frames"])) for r in rows]
    pairs = [a["frames"]["top"]==b["frames"]["top"] for a,b in zip(rows[::2],rows[1::2],strict=True)]
    def group(index):
        return {str(k):stats([c for c in cases if c["job"][index]==k])
                for k in sorted({c["job"][index] for c in cases})}
    groups = group(-2)
    total = stats(cases)
    passed = (total["edge"]["wrong"]==0 and total["avoided"]>0
              and groups["False"]["edge"]["correct"]>=.70*len(cases)/4)
    return dict(cases=cases,total=total,screen=groups,seeds=group(0),thickness=group(4),
                identical=pairs,passed=passed)


def manifest(root):
    files = [Path(__file__),Path(base.__file__),Path(vision.__file__),root/"PROTOCOL.md",
             *sorted((root/"dev").glob("*.xz")),root/"dev/summary.json"]
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def guard(root):
    if not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate failed")
    if manifest(root)!=json.loads((root/"frozen.json").read_bytes()):
        raise ValueError("frozen input changed")


def run(root,split,collect):
    if split=="holdout":
        guard(root)
    folder = root/split
    if collect:
        folder.mkdir()
        for i,job in enumerate(jobs(split)):
            with lzma.open(folder/f"{i:03}.xz","xb",preset=1) as f:
                f.write(json.dumps(capture(job),allow_nan=False).encode())
    rows = [json.loads(lzma.decompress(p.read_bytes())) for p in sorted(folder.glob("*.xz"))]
    result = analyze(rows,split)
    path = folder/"summary.json"
    if collect:
        base.write(path,result)
        if split=="dev" and result["passed"]:
            base.write(root/"frozen.json",manifest(root))
    elif json.loads(path.read_bytes())!=result:
        raise ValueError("replay drift")
    print(split,result["total"],sum(result["identical"]),result["passed"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["collect","verify"])
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--split",choices=SEEDS,default="dev")
    args = parser.parse_args()
    run(args.root,args.split,args.action=="collect")
