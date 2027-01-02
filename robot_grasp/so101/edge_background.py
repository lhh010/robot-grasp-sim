"""Matched support-edge replay with a physical background below the plate."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import support_edge as edge

ROOT = Path("experiments/edge_background")
ITEMS = {"dev": [(32,34,41,6),(36,38,43,8)],
         "holdout": [(30,36,40,5),(32,32,42,7),(34,38,43,6),(36,36,44,4),(38,34,42,8)]}
SEEDS = {"dev":range(10101000,10101004),"holdout":range(10102000,10102012)}
base, vision = edge.base, edge.vision
X, N, camera = edge.X, edge.N, edge.camera


def jobs(split):
    return [(seed,*dims,screen,pad) for seed in SEEDS[split] for dims in ITEMS[split]
            for screen in (False,True) for pad in (False,True)]


def capture(job, background):
    seed,w,l,h,t,screen,pad = job
    x,y = np.random.default_rng([seed,w,l,h,t]).uniform(-.001,.001,2)
    x += X
    w,l,h,t = np.array([w,l,h,t])/1000
    z = t if pad else 0.
    xml = []

    def box(center,half,color=".4 .4 .4"):
        xml.append(f'<geom type="box" pos="{" ".join(map(str,center))}" '
                   f'size="{" ".join(map(str,half))}" rgba="{color} 1"/>')

    if background:
        box([0,0,-.017],[.18,.15,.005])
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


def evaluate(row):
    bare, full = row["bare"], row["full"]
    if bare["job"]!=full["job"] or bare["xyz"]!=full["xyz"]:
        raise ValueError("unpaired state")
    def depth(r):
        return vision.decode(r["frames"]["top"][1],"<u2",(N,N))
    missing = (depth(bare)==0) & (depth(full)>0)
    a,b = (edge.decide(r["frames"]) for r in (bare,full))
    masked = depth(full).copy()
    masked[missing] = 0
    frames = dict(full["frames"],top=[full["frames"]["top"][0],vision.encode(masked)])
    return dict(job=bare["job"],bare=a,full=b,restored=int(missing.sum()),
                masked=edge.decide(frames)["top"])


def stats(cases):
    z = {k:edge.stats([dict(job=c["job"],**c[k]) for c in cases]) for k in ("bare","full")}
    z.update(restored=sum(c["restored"] for c in cases),
             gains=sum(not c["bare"]["top"] and c["full"]["top"] for c in cases),
             masked_gains=sum(not c["bare"]["top"] and c["full"]["top"] and c["masked"] for c in cases),
             rescue=sum(not c["job"][-1] and not c["bare"]["edge"] and c["full"]["edge"] for c in cases),
             regress=sum(not c["job"][-1] and c["bare"]["edge"] and not c["full"]["edge"] for c in cases))
    return z


def analyze(rows,split):
    if [tuple(r["bare"]["job"]) for r in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases = [evaluate(r) for r in rows]
    def group(index):
        return {str(k):stats([c for c in cases if c["job"][index]==k])
                for k in sorted({c["job"][index] for c in cases})}
    groups = group(-2)
    total = stats(cases)
    passed = (total["full"]["edge"]["wrong"]==0 and total["full"]["avoided"]>0
              and total["rescue"]>total["regress"]
              and groups["False"]["full"]["edge"]["correct"]>=.70*len(cases)/4)
    return dict(cases=cases,total=total,screen=groups,seeds=group(0),width=group(1),passed=passed)


def manifest(root):
    files = [Path(__file__),Path(edge.__file__),Path(base.__file__),Path(vision.__file__),root/"PROTOCOL.md",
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
                f.write(json.dumps(dict(bare=capture(job,False),full=capture(job,True)),allow_nan=False).encode())
    rows = [json.loads(lzma.decompress(p.read_bytes())) for p in sorted(folder.glob("*.xz"))]
    result = analyze(rows,split)
    path = folder/"summary.json"
    if collect:
        base.write(path,result)
        if split=="dev" and result["passed"]:
            base.write(root/"frozen.json",manifest(root))
    elif json.loads(path.read_bytes())!=result:
        raise ValueError("replay drift")
    print(split,result["total"],result["passed"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["collect","verify"])
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--split",choices=SEEDS,default="dev")
    args = parser.parse_args()
    run(args.root,args.split,args.action=="collect")
