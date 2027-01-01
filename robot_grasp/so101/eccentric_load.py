"""Paired eccentric centers of mass in a matched-total bench audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import moment_check as q

s,g,t,r,v = q.s,q.g,q.t,q.r,q.v
ROOT = Path("experiments/eccentric_load")
SEEDS = {"dev":range(9911000,9911003),"holdout":range(9910100,9910108)}
ITEMS = {"dev":(("box",35,44),("cylinder",41,50)),
         "holdout":(("box",34,43),("box",45,54),("cylinder",39,47),("cylinder",48,56))}
SCENES = ("gap","press")
OFFSETS = (-4,0,4)


def jobs(split):
    return [(split,a,w,h,k,m,scene,n,offset) for k in SEEDS[split] for a,w,h in ITEMS[split]
            for scene in SCENES for m,n in q.PAIRS[:2] for offset in OFFSETS]


def displacement(model,data,body):
    return 1000*(data.xmat[body].reshape(3,3).T@(data.xipos[body]-data.xpos[body]))


def eccentric_bench(args,offset_mm):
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
    base,_ = t.bench(args)
    body = base.geom_bodyid[base.geom("target").id]
    inertia = " ".join(str(x) for x in base.body_inertia[body])
    inertial = (f'<inertial pos="{offset_mm/1000} 0 0" mass="{mass/1000}" diaginertia="{inertia}"/>'
                if offset_mm else "")
    model = mj.MjModel.from_xml_string(f"""<mujoco>
    <visual><global offwidth="320" offheight="320"/></visual>
    <worldbody><geom name="desk" type="box" pos=".39 -.12 -.035" size=".49 .43 .035" friction=".3"/>
    <camera name="overhead" pos="{v.CAM[0]} {v.CAM[1]} {v.CAM[2]}" fovy="{v.FOV}"/>
    <body pos="{xy[0]} {xy[1]} {h/2000+.002}" euler="0 0 {yaw}"><freejoint/>
    {inertial}<geom name="target" type="{shape}" size="{size}" mass="{mass/1000}" friction="1"/></body>
    <body name="neighbor" pos="{q[0]} {q[1]} {z}" euler="0 0 {yaw}"><freejoint/>
    <geom name="other" type="box" size=".008 .008 .008" mass=".02" friction=".2"/></body>
    </worldbody></mujoco>""")
    return model,direction


def simulate(job):
    args,mass,offset = job[:-2],job[-2],job[-1]
    scene = args[-1]
    m,direction = eccentric_bench(args,offset)
    d = mj.MjData(m)
    ids = [m.geom(k).id for k in ("desk","target","other")]
    neighbor = m.body("neighbor").id
    target = m.geom_bodyid[ids[1]]
    m.body_inertia[neighbor] *= 28/20
    m.body_mass[neighbor] = .028
    mj.mj_setConst(m,d)
    mj.mj_resetData(m,d)
    start = d.qpos[:7].copy()
    d.qpos[0] = v.CAM[0]+.21
    mj.mj_step(m,d,nstep=800)
    before = q.d.snapshot(m,d)
    prior = []
    for _ in range(800):
        mj.mj_step(m,d)
        desk,_ = t.sample(m,d,*ids)
        prior.append([p[:3] for p in desk])
    d.qpos[:7] = start
    d.qvel[:6] = 0
    saved = d.qpos.copy(),d.qvel.copy()
    m.body_inertia[neighbor] *= mass/28
    m.body_mass[neighbor] = mass/1000
    mj.mj_setConst(m,d)
    d.qpos[:],d.qvel[:] = saved
    d.qacc_warmstart[:] = 0
    contacts,forces = [],[]
    for i in range(1600):
        d.xfrc_applied[neighbor,:2] = -direction*t.drive(scene,i)
        mj.mj_step(m,d)
        desk,pair = t.sample(m,d,*ids)
        forces.append(pair)
        if i==799:
            after = q.d.snapshot(m,d)
        if i>=800:
            contacts.append(desk)
    actual = displacement(m,d,target)
    np.testing.assert_allclose(actual,[offset,0,0],rtol=0,atol=1e-8)
    return dict(offset=offset,actual=actual.tolist(),args=args,before=before,prior=prior,depth=after,contacts=contacts,forces=forces,
                touching=sum(x[0]>0 for x in forces[800:]),neighbor_g=mass)




def analyze(rows,split,probe):
    if [(*x["args"],x["neighbor_g"],x["offset"]) for x in rows]!=jobs(split):
        raise ValueError("cohort drift")
    devices = {k:g.hardware(probe,k) for k in SEEDS[split]}
    if not all(g.valid_device(dev) for dev in devices.values()):
        raise ValueError("invalid device")
    cases = []
    for x in rows:
        np.testing.assert_allclose(x["actual"],[x["offset"],0,0],rtol=0,atol=1e-8)
        cases.append(dict(q.evaluate(x,devices[x["args"][4]]),offset=x["offset"]))
    z = {str(i):q.summarize([x for x in cases if x["offset"]==i]) for i in OFFSETS}
    for i in OFFSETS:
        for name in ("box","cylinder"):
            z[f"{i}_{name}"] = q.summarize([x for x in cases if x["offset"]==i and x["args"][1]==name])
    z.update(all=q.summarize(cases),active=q.summarize([x for x in cases if x["active"]]),
             inactive=q.summarize([x for x in cases if not x["active"]]))
    ok = (not any(x["ever"] for x in cases if x["args"][-1]=="gap") and
          sum(x["ever"] for x in cases if x["args"][-1]=="press")>=len(cases)/4
          and z["all"]["visual"]["heavy_as_light"]>0)
    accepted = all(z[str(i)]["moment"]["heavy_as_light"]==0 and
                   z[str(i)]["moment"]["light"]>=z[str(i)]["n"]/4 for i in OFFSETS)
    pairs = [(a,b) for a,b in zip(cases[1::3],cases[2::3],strict=True) if a["args"][-2]==155]
    changes = {}
    for mode in q.MODES:
        delta = [(x["args"][4],int(y[mode] is True)-int(x[mode] is True)) for x,y in pairs]
        changes[mode] = dict(new=sum(v>0 for _,v in delta),blocked=sum(v<0 for _,v in delta))
        if split=="holdout":
            blocks = [sum(v for k,v in delta if k==seed) for seed in SEEDS[split]]
            draws = np.random.default_rng(991).integers(8,size=(10000,8))
            changes[mode]["interval"] = np.quantile(np.array(blocks)[draws].sum(1),[.025,.975]).tolist()
    return dict(cases=cases,groups=z,passed=ok,separable=ok and accepted,changes=changes)


def collect(task):
    path,args = task
    data = [simulate(x) for x in args]
    path.write_bytes(lzma.compress(json.dumps(data,allow_nan=False).encode(),preset=3))


def smoke(root):
    root.mkdir(parents=True,exist_ok=True)
    args = ("dev","box",35,44,9919000,155,"press",8)
    probe = json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes()))
    device = g.hardware(probe,args[4])
    zero = simulate((*args,0))
    baseline = q.simulate(args)
    if any(zero[k]!=x for k,x in baseline.items()) or q.evaluate(zero,device)!=q.evaluate(baseline,device):
        raise ValueError("zero-offset physics mismatch")
    r.write_json(root/"smoke.json",dict(parity=True,cases=[q.evaluate(simulate((*args,i)),device)
                                                         for i in OFFSETS]))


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
        tasks = [(out/f"{i:03}.xz",cohort[i:i+3]) for i in range(0,len(cohort),3)]
        with ProcessPoolExecutor(opt.workers) as pool:
            list(pool.map(collect,tasks))
    rows = [x for p in sorted(out.glob("*.xz")) for x in json.loads(lzma.decompress(p.read_bytes()))]
    result = analyze(rows,split,json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes())))
    if opt.action=="verify":
        if result!=json.loads((out/"summary.json").read_bytes()):
            raise ValueError("replay drift")
    else:
        r.write_json(out/"summary.json",result)
    print(split,result["passed"],result["separable"],result["changes"])


if __name__=="__main__":
    main()
