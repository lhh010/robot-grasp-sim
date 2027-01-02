"""Static tabletop dual support plates and reverse-load-transfer audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import contact_transfer as t

s,v,r=t.s,t.v,t.r
ROOT=Path("experiments/dual_plate_transfer")
SEEDS={"dev":range(9961000,9961002),"holdout":range(9962000,9962012)}
ITEMS={"dev":(("box",32,36),("cylinder",40,43)),
       "holdout":(("box",34,38),("box",38,45),("cylinder",42,48))}
PAIRS=((135,48),(155,28))
SCENES=("isolated","bridge","straddle")
OFFSETS=(-2,0,2)
STREAMS=("stress","missing","bad_cal","left_low","common_low")
MODES=("whole","left","guard","checked")


def jobs(split):
    return [(split,shape,w,h,k,m,n,scene,off) for k in SEEDS[split]
            for shape,w,h in ITEMS[split] for m,n in PAIRS for scene in SCENES for off in OFFSETS]


def bench(job):
    _,shape,w,h,seed,mass,n,scene,offset=job
    rng=np.random.default_rng([996,seed,w,h])
    cx,cy=v.CAM[:2]
    x=cx-.028+rng.uniform(-.001,.001)
    y=cy+rng.uniform(-.002,.002)
    # Known support geometry; separate plate contacts, both objects dynamic.
    ny=y+(.036 if scene=="straddle" else 0.)
    nx=x+.056
    if scene=="isolated":
        size=f"{w/2000} {w/2000} {h/2000}" if shape=="box" else f"{w/2000} {h/2000}"
        body=f'<inertial pos="{offset/1000} 0 {h/2000}" mass="{mass/1000}" diaginertia=".00003 .00003 .00003"/><geom name="target" type="{shape}" pos="0 0 {h/2000}" size="{size}" friction=".8"/>'
    else:
        # Two feet: left foot at plate, right at either neighbor top or right plate.
        # Narrow contact footprint supports a measurable share away from the target plate.
        top=h/1000
        right_floor=.016 if scene=="bridge" else 0.
        gap=top-.008
        body=f'''<inertial pos="{(7+offset)/1000} 0 {top/2}" mass="{mass/1000}" diaginertia=".00003 .00004 .00004"/>
        <geom name="target" type="box" pos=".028 0 {top-.004}" size=".034 {w/4000} .004" friction=".8"/>
        <geom name="leftfoot" type="box" pos="0 0 {gap/2}" size=".0025 .009 {gap/2}" friction=".8"/>
        <geom name="rightfoot" type="box" pos=".056 0 {(gap+right_floor)/2}" size=".003 .006 {(gap-right_floor)/2}" friction=".8"/>'''
    model=mj.MjModel.from_xml_string(f'''<mujoco>
    <visual><global offwidth="320" offheight="320"/></visual>
    <worldbody>
      <geom name="base" type="box" pos="{cx} {cy} -.045" size=".14 .10 .020" friction=".3"/>
      <body name="left_plate" pos="{cx-.05} {cy} -.006"><geom name="left_plate_geom" type="box" size=".048 .060 .006" friction=".8"/></body>
      <body name="right_plate" pos="{cx+.05} {cy} -.006"><geom name="right_plate_geom" type="box" size=".048 .060 .006" friction=".8"/></body>
      <camera name="overhead" pos="{cx} {cy} {v.CAM[2]}" fovy="{v.FOV}"/>
      <body name="target_body" pos="{x} {y} .001"><freejoint/>{body}</body>
      <body name="neighbor" pos="{nx} {ny} .009"><freejoint/><geom name="other" type="box" size=".010 .010 .008" mass="{n/1000}" friction=".8"/></body>
    </worldbody></mujoco>''')
    return model


def sample(model,data):
    left=model.geom("left_plate_geom").id
    right=model.geom("right_plate_geom").id
    base=model.geom("base").id
    target=model.body("target_body").id
    neighbor=model.body("neighbor").id
    total=np.zeros(3)
    target_plate=np.zeros(3)
    transfer=0.
    f=np.empty(6)
    for i,con in enumerate(data.contact):
        if con.efc_address<0:
            continue
        mj.mj_contactForce(model,data,i,f)
        a,b=con.geom
        az,bz=model.geom_bodyid[a],model.geom_bodyid[b]
        # world vertical force on geom b (and opposite on a), in gram equivalents
        z=float(con.frame.reshape(3,3)[:,2]@f[:3])*1000/9.81
        for j,plate in enumerate((left,right,base)):
            if plate==a:
                total[j]+=z
                if bz==target:
                    target_plate[j]+=z
            elif plate==b:
                total[j]-=z
                if az==target:
                    target_plate[j]-=z
        if az==neighbor and bz==target:
            transfer+=z
        elif az==target and bz==neighbor:
            transfer-=z
    return [*total.tolist(),*target_plate.tolist(),transfer]


def snapshot(m,d):
    with mj.Renderer(m,height=v.PIXELS,width=v.PIXELS) as renderer:
        renderer.enable_depth_rendering()
        renderer.update_scene(d,camera="overhead")
        return s.w.codec.encode(renderer.render().astype("<f4"))


def simulate(job):
    m=bench(job)
    d=mj.MjData(m)
    mj.mj_step(m,d,nstep=800)
    before=snapshot(m,d)
    trace=[]
    for _ in range(800):
        mj.mj_step(m,d)
        trace.append(sample(m,d)+[float(max(np.linalg.norm(d.qvel[:3]),np.linalg.norm(d.qvel[6:9])))])
    after=snapshot(m,d)
    return dict(job=job,before=before,after=after,trace=trace,end=d.qpos.tolist())


def clearance(depth):
    image=s.w.codec.decode(depth)
    if image.shape!=(v.PIXELS,v.PIXELS) or not np.isfinite(image).all() or image.min()<=0:
        return False
    h=1000*(v.CAM[2]-image.astype(float))
    y,x=np.where(h>5)
    if len(x)<200:
        return False
    xy=1000*(v.world_xy(x-v.ROI,y-v.ROI,image[y,x].astype(float))-v.CAM[:2])
    left=xy[:,0]<-5
    right=xy[:,0]>5
    # Known support under each visible footprint, with 3mm plate-edge reserve.
    if (not np.all(left|right) or left.sum()<100 or right.sum()<100 or
        np.max(np.abs(xy[:,0]))>95 or np.max(np.abs(xy[:,1]))>57):
        return False
    height=h[y,x]
    return bool(np.sum(height[left]>20)>=100 and np.max(height[right])<=20)


def mass_upper(reading,unload,valid=True):
    if not valid or reading is None or unload is None or not np.isfinite([reading,unload]).all() or unload<0:
        return None
    return float(reading+4+unload)


def classify(reads,visible,mode):
    l,rr,total=reads
    if mode=="whole":
        mass=mass_upper(total,0)
        return None if mass is None else mass<145
    if mode in ("guard","checked") and (not visible or rr is None):
        return None
    if mode=="checked" and (l is None or total is None or abs(l+rr-total)>12):
        return None
    upper=mass_upper(l,0)
    return None if upper is None else upper<145


def sensor(trace,job,stream):
    raw=np.asarray(trace)
    # Only sensor simulation has access to plate reactions. No object labels.
    loads=(raw[:,0],raw[:,1],raw[:,0]+raw[:,1])
    types={"stress":("stress","stress","stress"),
           "missing":("missing","stress","stress"),"bad_cal":("bad_cal","stress","stress"),
           "left_low":("partial","stress","stress"),"common_low":("partial","stress","partial")}
    readings=[]
    for i,series in enumerate(loads):
        keys=[*job[:5],None,None]
        keys[4]+=i*1000000
        scale=series.reshape(-1,10).mean(1).tolist()
        obs=r.table_scale.decide(*r.table_scale.sample(dict(args=keys,scale=scale),types[stream][i]),800)
        readings.append(obs["estimate"] if obs["light"] is not None else None)
    return readings


def evaluate(row):
    job=row["job"]
    data=np.asarray(row["trace"])
    if data.shape!=(800,8) or not np.isfinite(data).all():
        raise ValueError("invalid trace")
    window=data[200:700]
    avg=window.mean(0)
    # Truth only for evaluation: target missing from left plate, transfer, support balance.
    mass,n=job[5:7]
    visible=clearance(row["before"]) and clearance(row["after"])
    out=dict(job=job,visible=visible,plate=avg[:3].tolist(),target_plate=avg[3:6].tolist(),
             transfer=float(avg[6]),under=float(mass-avg[3]),balance=float(max(abs(avg[:3].sum()-mass-n),abs(avg[3:6].sum()+avg[6]-mass))),
             speed=float(np.max(window[:,7])),streams={})
    for stream in STREAMS:
        readings=sensor(row["trace"],job,stream)
        out["streams"][stream]=dict(readings=readings,**{mode:classify(readings,visible,mode) for mode in MODES})
    return out


def counts(group,stream,mode):
    pairs=[(x["job"][5],x["streams"][stream][mode]) for x in group]
    z=r.table_scale.counts(pairs)
    yes=[x for x in group if x["streams"][stream][mode] is True]
    z.update(under=sum(x["under"]>5 for x in yes),unstable=sum(x["speed"]>.002 for x in yes))
    return z


def summarize(group):
    return dict(n=len(group),visible=sum(x["visible"] for x in group),
                transfer10=sum(x["transfer"]>10 for x in group),
                right10=sum(x["target_plate"][1]>10 for x in group),
                max_balance=max(x["balance"] for x in group),
                max_speed=max(x["speed"] for x in group),
                **{stream:{mode:counts(group,stream,mode) for mode in MODES} for stream in STREAMS})


def analyze(rows,split):
    if [tuple(x["job"]) for x in rows]!=jobs(split):
        raise ValueError("cohort drift")
    cases=[evaluate(x) for x in rows]
    groups={k:summarize([x for x in cases if x["job"][-2]==k]) for k in SCENES}
    groups["all"]=summarize(cases)
    z=groups["all"]
    physical=(z["max_balance"]<2 and z["max_speed"]<=.002
        and not any(abs(x["transfer"])>5 for x in cases if x["job"][-2]=="isolated")
        and groups["bridge"]["transfer10"]>=groups["bridge"]["n"]/2
        and groups["straddle"]["right10"]>=groups["straddle"]["n"]/2)
    passed=(physical and groups["isolated"]["stress"]["checked"]["light"]>=groups["isolated"]["n"]/4
            and all(not any(z[stream]["checked"][k] for k in ("heavy_as_light","under","unstable")) for stream in STREAMS)
            and all(z[stream]["checked"]["missing"]==z["n"] for stream in ("missing","bad_cal")))
    return dict(cases=cases,groups=groups,physical=physical,passed=passed)


def collect(task):
    path,items=task
    rows=[simulate(x) for x in items]
    path.write_bytes(lzma.compress(json.dumps(rows,separators=(",",":"),allow_nan=False).encode(),preset=3))


def manifest(root):
    files=[Path(__file__),root/"PROTOCOL.md",root/"smoke.json",root/"smoke-raw.xz",
           *sorted((root/"dev").glob("*.xz")),root/"dev/summary.json"]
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
        rows=[simulate(("dev","box",32,36,9969000,m,n,scene,0)) for m,n in PAIRS for scene in SCENES]
        with (opt.root/"smoke-raw.xz").open("xb") as f:
            f.write(lzma.compress(json.dumps(rows,allow_nan=False).encode(),preset=3))
        data=[evaluate(x) for x in rows]
        r.write_json(opt.root/"smoke.json",data)
        print(json.dumps(data,indent=2))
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
        r.write_json(out/"summary.json",result)
        if opt.split=="dev" and result["passed"]:
            r.write_json(opt.root/"frozen.json",manifest(opt.root))
    print(json.dumps({k:result[k] for k in ("physical","passed","groups")},indent=2))


if __name__=="__main__":
    main()
