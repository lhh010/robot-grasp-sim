"""Contact and vertical load transfer on the depth-selected pressure bench."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import contour_cells as c

s,g,v,r = c.s,c.g,c.v,c.r
ROOT = Path("experiments/contact_transfer")
SEEDS = {"dev":range(9881000,9881004),"holdout":range(9880100,9880112)}
ITEMS = {"dev":(("box",34,43),("box",46,54),("cylinder",42,50)),
         "holdout":(("box",35,44),("box",43,52),("box",50,57),
                    ("cylinder",40,48),("cylinder",48,56))}
SCENES = ("gap","press","push","overlap")
MODES = ("whole","contour","guard")
WINDOW = slice(200,700)


def jobs(split):
    return [(split,t,w,h,k,m,scene) for k in SEEDS[split] for t,w,h in ITEMS[split]
            for m in (135,155) for scene in SCENES]


def bench(args):
    _,shape,width,h,k,mass,scene = args
    rng = np.random.default_rng([988,k,width,h])
    xy = np.asarray(v.CAM[:2])+rng.uniform(-.003,.003,2)
    yaw = rng.uniform(-15,15)
    direction = g.rotation(yaw)[:,0]
    dims = [width,width,h] if shape=="box" else [width,h]
    size = " ".join(str(d/2000) for d in dims)
    offset = {"gap":18.,"press":8.2,"push":14.,"overlap":-5.}[scene]
    q = xy+direction*(width/2+offset)/1000
    z = .010+(h/1000 if scene=="overlap" else 0.)
    model = mj.MjModel.from_xml_string(f"""<mujoco>
    <visual><global offwidth="320" offheight="320"/></visual>
    <worldbody><geom name="desk" type="box" pos=".39 -.12 -.035" size=".49 .43 .035" friction=".3"/>
    <camera name="overhead" pos="{v.CAM[0]} {v.CAM[1]} {v.CAM[2]}" fovy="{v.FOV}"/>
    <body pos="{xy[0]} {xy[1]} {h/2000+.002}" euler="0 0 {yaw}"><freejoint/>
    <geom name="target" type="{shape}" size="{size}" mass="{mass/1000}" friction="1"/></body>
    <body name="neighbor" pos="{q[0]} {q[1]} {z}" euler="0 0 {yaw}"><freejoint/>
    <geom name="other" type="box" size=".008 .008 .008" mass=".02" friction=".2"/></body>
    </worldbody></mujoco>""")
    return model,direction


def drive(scene,i):
    if scene=="press":
        return .08
    return .145 if scene=="push" and 250<=i<290 else 0.


def sample(model,d,desk,target,other):
    contacts = []
    normal = downward = 0.
    wrench = np.empty(6)
    for j,contact in enumerate(d.contact):
        if contact.efc_address<0:
            continue
        mj.mj_contactForce(model,d,j,wrench)
        a,b = contact.geom
        fz = float(contact.frame.reshape(3,3)[:,2]@wrench[:3])
        if desk in (a,b):
            grams = (fz if a==desk else -fz)*1000/9.81
            contacts.append([*contact.pos[:2].tolist(),grams,int(target in (a,b))])
        elif {a,b}=={target,other}:
            normal += max(0.,float(wrench[0]))
            downward += (fz if a==target else -fz)*1000/9.81
    return contacts,[normal,downward]


def simulate(args):
    m,direction = bench(args)
    d = mj.MjData(m)
    if m.opt.timestep!=.002 or m.opt.gravity[2]!=-9.81:
        raise ValueError("bench timing or gravity")
    ids = [m.geom(k).id for k in ("desk","target","other")]
    body = m.body("neighbor").id
    contacts,forces = [],[]
    for i in range(1600):
        d.xfrc_applied[body,:2] = -direction*drive(args[-1],i)
        mj.mj_step(m,d)
        desk,pair = sample(m,d,*ids)
        forces.append(pair)
        if i==799:
            with mj.Renderer(m,height=v.PIXELS,width=v.PIXELS) as renderer:
                renderer.enable_depth_rendering()
                renderer.update_scene(d,camera="overhead")
                depth = renderer.render().astype("<f4")
        if i>=800:
            contacts.append(desk)
    return dict(args=args,depth=s.w.codec.encode(depth),contacts=contacts,forces=forces,
                touching=sum(x[0]>0 for x in forces[800:]))


def spread(depth):
    if (depth.shape!=(v.PIXELS,v.PIXELS) or not np.isfinite(depth).all()
            or np.min(depth)<=0):
        return None
    mask = v.CAM[2]-depth>.005
    mid = v.PIXELS//2
    if not mask[mid,mid]:
        return None
    todo = [(mid,mid)]
    mask[mid,mid] = False
    for y,x in todo:
        if min(y,x)<2 or max(y,x)>=v.PIXELS-2:
            return None
        for i,j in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
            if mask[i,j]:
                mask[i,j] = False
                todo.append((i,j))
    if len(todo)<150:
        return None
    y,x = np.array(todo).T
    heights = (v.CAM[2]-depth[y,x].astype(float))*1000
    return float(np.ptp(np.quantile(heights,[.05,.95])))


def guard(light,span):
    return light if span is not None and 0<=span<=8 else None


def evaluate(row,device):
    if len(row["forces"])!=1600 or len(row["contacts"])!=800:
        raise ValueError("incomplete record")
    a = c.evaluate(row,device)
    z = spread(s.w.codec.decode(row["depth"]))
    force = np.asarray(row["forces"])
    if not np.isfinite(force).all() or force.shape!=(1600,2):
        raise ValueError("invalid force data")
    window = force[800:][WINDOW]
    transfer = float(window[:,1].mean())
    _,_,target = s.packets(row["contacts"],16)
    support = float(target[20:70].mean())
    mass = row["args"][-2]
    data,indices,n = s.w.pack([[p[:3] for p in step] for step in row["contacts"]])
    pose = [*device["origin"],device["angle"]]
    whole = s.w.integrate((data,indices,n),pose,104)
    direct = s.w.integrate(s.w.pack([[p[:3] for p in step if p[3]] for step in row["contacts"]]),pose,104)
    obs = dict(args=[*row["args"][:5],None,None],scale=whole)
    light = r.table_scale.decide(*r.table_scale.sample(obs,"stress"),800)["light"]
    baseline = a["contour"]
    return dict(args=row["args"],ever=bool((force[:,0]>0).any()),steps=int((window[:,0]>0).sum()),
                mean_normal=float(window[:,0].mean()),peak=float(force[:,0].max()),transfer=transfer,
                support=support,balance=abs(support-mass-transfer),span=z,omitted=a["omitted"],
                whole=dict(light=light,lost=float(support-np.mean(direct[20:70])),extra=float(np.mean(whole[20:70])-np.mean(direct[20:70]))),
                contour=baseline,guard=dict(baseline,light=guard(baseline["light"],z)))

def count(cases,mode):
    z = r.table_scale.counts([(x["args"][-2],x[mode]["light"]) for x in cases])
    z.update(extra=sum((x[mode]["extra"] or 0)>5 for x in cases),
             leaked=sum((x[mode]["lost"] or 0)>5 and x[mode]["light"] is True for x in cases),
             loaded=sum(abs(x["transfer"])>5 and x[mode]["light"] is True for x in cases))
    return z


def summarize(cases):
    out = {m:count(cases,m) for m in MODES}
    return dict(**out,n=len(cases),light_n=sum(x["args"][-2]==135 for x in cases),
                ever=sum(x["ever"] for x in cases),active=sum(x["steps"]>0 for x in cases),
                transferred=sum(abs(x["transfer"])>5 for x in cases),
                transfer=float(np.mean([x["transfer"] for x in cases])) if cases else None)


def separable(t):
    z = t["all"]["guard"]
    active = t["active"]
    return (not any(z[k] for k in ("heavy_as_light","leaked","loaded"))
            and t["gap"]["guard"]["light"]>=t["gap"]["light_n"]/2
            and 0<active["light_n"]<=4*active["guard"]["light"])


def analyze(rows,split,probe):
    if [tuple(x["args"]) for x in rows]!=jobs(split):
        raise ValueError("cohort mismatch")
    devices = {k:g.hardware(probe,k) for k in SEEDS[split]}
    cases = [evaluate(x,devices[x["args"][4]]) for x in rows]
    t = {scene:summarize([x for x in cases if x["args"][-1]==scene]) for scene in SCENES}
    t.update(all=summarize(cases),active=summarize([x for x in cases if x["steps"]]),
             inactive=summarize([x for x in cases if not x["steps"]]))
    balance = max(x["balance"] for x in cases)
    passed = (all(g.valid_device(d) for d in devices.values()) and balance<2 and not t["gap"]["ever"]
              and all(t[m]["ever"]>=t[m]["n"]/2 for m in ("press","push"))
              and t["overlap"]["transferred"]>=t["overlap"]["n"]/2 and not any(x["omitted"] for x in cases))
    interval = None
    if split=="holdout":
        delta = []
        for k in SEEDS[split]:
            group = [x for x in cases if x["args"][4]==k]
            delta.append(count(group,"guard")["light"]-count(group,"contour")["light"])
        draws = np.random.default_rng(988).integers(12,size=(10000,12))
        interval = np.quantile(np.asarray(delta)[draws].sum(1),[.025,.975]).tolist()
    return dict(cases=cases,totals=t,passed=passed,separable=passed and separable(t),
                max_balance=balance,interval=interval)


def collect(task):
    path,args = task
    data = [simulate(x) for x in args]
    path.write_bytes(lzma.compress(json.dumps(data,allow_nan=False).encode(),preset=3))


def smoke(root):
    root.mkdir(parents=True,exist_ok=True)
    probe = json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes()))
    d = g.hardware(probe,9889000)
    cases = [evaluate(simulate(("dev","box",34,43,9889000,135,scene)),d) for scene in SCENES]
    if cases[0]["ever"] or abs(cases[-1]["transfer"]-20)>2:
        raise ValueError("smoke parity")
    r.write_json(root/"smoke.json",cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("smoke","collect","verify"))
    parser.add_argument("--split",choices=tuple(SEEDS),default="dev")
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--workers",type=int,default=4)
    opt = parser.parse_args()
    root,split = opt.root,opt.split
    if opt.action=="smoke":
        smoke(root)
        return
    if split=="holdout" and not json.loads((root/"dev/summary.json").read_bytes())["passed"]:
        raise ValueError("development gate")
    out = root/split
    if opt.action=="collect":
        out.mkdir(exist_ok=False,parents=True)
        cohort = jobs(split)
        tasks = [(out/f"{i:03}.xz",cohort[i:i+4]) for i in range(0,len(cohort),4)]
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(collect,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    result = analyze(rows,split,json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes())))
    if opt.action=="verify":
        if result!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        r.write_json(out/"summary.json",result)
    print(split,result["passed"],result["separable"],result["interval"])


if __name__=="__main__":
    main()
