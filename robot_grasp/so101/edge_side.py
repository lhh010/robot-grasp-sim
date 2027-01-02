"""Equal-budget low-view choice using overhead occupancy."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import support_edge as edge

ROOT = Path("experiments/edge_side")
ITEMS = {"dev": [(32,38,41,7),(36,34,43,6)],
         "holdout": [(30,36,41,6),(32,38,43,7),(34,32,43,4),(36,34,44,8),(38,36,42,5)]}
SEEDS = {"dev":range(10201000,10201004),"holdout":range(10202000,10202012)}
SCREENS = ("front","back","both","none")
MODES = ("front","back","active","upper")
base, vision = edge.base, edge.vision
X, N = edge.X, edge.N


def camera(key):
    if key=="back":
        pos,rot = edge.camera("low")
        mirror = np.diag([-1.,-1.,1.])
        return pos*[1.,-1.,1.],mirror@rot
    return edge.camera("low" if key=="front" else key)


def jobs(split):
    return [(seed,*dims,screen,pad) for seed in SEEDS[split] for dims in ITEMS[split]
            for screen in SCREENS for pad in (False,True)]


def capture(job, pad_color='.4 .4 .4', inset=.005):
    seed,w,l,h,t,screen,pad = job
    x,y = np.random.default_rng([seed,w,l,h,t]).uniform(-.001,.001,2)
    x += X
    w,l,h,t = np.array([w,l,h,t])/1000
    z = t if pad else 0.
    xml = []

    def box(center,half,color=".4 .4 .4"):
        xml.append(f'<geom type="box" pos="{" ".join(map(str,center))}" '
                   f'size="{" ".join(map(str,half))}" rgba="{color} 1"/>')

    box([0,0,-.017],[.18,.15,.005])
    box([X,0,-.005],[.032,.08,.005])
    box([x,y,(h+z)/2],[w/2,l/2,(h-z)/2],".08 .80 .12")
    box([x,y,h+.0005],[.006,.006,.0005],".90 .04 .04")
    if pad:
        box([x,y,t/2],[w/2-inset,l/2-inset,t/2],pad_color)
    if screen in ("both","back"):
        box([x,y+.043,.009],[.032,.004,.009])
    if screen in ("both","front"):
        box([x,y-.043,.009],[.032,.004,.009])
    for key in ("top","front","back"):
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
        for key in ("top","front","back"):
            renderer.update_scene(data,camera=key)
            rgb = vision.encode(renderer.render())
            renderer.enable_depth_rendering()
            dep = renderer.render()
            frames[key] = [rgb,vision.encode(np.where((dep>0)&(dep<6.55),
                           np.rint(dep*10000),0).astype("<u2"))]
            renderer.disable_depth_rendering()
    return dict(job=list(job),frames=frames,xyz=[float(x),float(y),float(z)])


def choose(obs,c):
    x,y = c["center"]
    xx,yy,zz = obs["world"].transpose(2,0,1)
    valid = (obs["depth"]>0) & (abs(xx-x)<=.020) & (zz>=.008) & (zz<=.028)
    counts = {}
    for key,sign in (("front",-1),("back",1)):
        distance = (yy-y)*sign
        counts[key] = int(np.sum(valid & (distance>=.030) & (distance<=.056)))
    return ("back" if counts["front"]>=12 and counts["back"]<counts["front"] else "front"),counts


def count(frame,key,c):
    if key=="front":
        return edge.columns(frame,c)
    if key!="back":
        raise ValueError(key)
    # Rotate 180 degrees about the local vertical through the camera pair.
    x,y = c["center"]
    return edge.columns(frame,dict(c,center=[2*X-x,-y]))


def decide(frames,mode):
    if mode not in MODES:
        raise ValueError(mode)
    obs = base.observe(frames["top"],"top")
    fit = base.fit(obs,base.BAYS[1])
    if fit is None or fit["margin"]<.003 or fit["top"]>.046:
        return dict(admit=False,frames=1,columns={},counts={})
    side,counts = choose(obs,fit)
    views = ("front","back") if mode=="upper" else (side if mode=="active" else mode,)
    cols = {v:count(frames[v],v,fit) for v in views}
    return dict(admit=max(cols.values())>=6,frames=1+len(cols),columns=cols,counts=counts)


def stats(cases):
    out = {}
    for mode in MODES:
        good = [c for c in cases if not c["job"][-1]]
        out[mode] = dict(correct=sum(c[mode]["admit"] for c in good),
            wrong=sum(c[mode]["admit"] and c["job"][-1] for c in cases),
            reject=sum(not c[mode]["admit"] for c in cases),
            frames=sum(c[mode]["frames"] for c in cases),
            rescue=sum(c["active"]["admit"] and not c[mode]["admit"] for c in good),
            regress=sum(not c["active"]["admit"] and c[mode]["admit"] for c in good))
    return out


def analyze(rows,split):
    if [tuple(r["job"]) for r in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases = [dict(job=r["job"],**{m:decide(r["frames"],m) for m in MODES}) for r in rows]
    def group(index):
        return {str(k):stats([c for c in cases if c["job"][index]==k])
                for k in sorted({c["job"][index] for c in cases})}
    total = stats(cases)
    equal = all(c["front"]["frames"]==c["back"]["frames"]==c["active"]["frames"] for c in cases)
    both = group(-2)["both"]["active"]
    z = total["active"]
    passed = (equal and not z["wrong"] and not both["correct"] and
              z["correct"]>max(total["front"]["correct"],total["back"]["correct"])
              and z["correct"]>=.75*len(cases)*3/8)
    return dict(cases=cases,total=total,screen=group(-2),seeds=group(0),equal=equal,passed=passed)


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
    print(split,result["total"],result["passed"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["collect","verify"])
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--split",choices=SEEDS,default="dev")
    args = parser.parse_args()
    run(args.root,args.split,args.action=="collect")
