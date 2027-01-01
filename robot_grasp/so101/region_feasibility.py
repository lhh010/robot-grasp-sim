"""Hypothetical square region replay and nominal resolution audit, not hardware."""
import argparse
import hashlib
import json
import lzma
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from robot_grasp.so101 import relative_motion as a

s,g,q,v,r,t=a.s,a.g,a.q,a.v,a.r,a.t
ROOT=Path("experiments/region_feasibility")
SIZES=(104,130,156)
BOUNDS={"arbitrary":8., "conditional_2deg":8*math.sin(math.radians(1)), "zero_com":0.}
ARMS=("sphere","plane","limited")
SEEDS=range(9941000,9941002)


def nominal_min_length(com, axes=1., total=163., target=135., margin=4., threshold=145.):
    """Strict threshold requires L greater than returned value; ideal nominal data."""
    # projected delta errors: 2 * .5 mm times direction L1 norm
    denom=threshold-(total+margin)*target/total
    if denom<=0:
        return None
    return max(40.,com+2*axes,(threshold*com+(total+margin)*2*axes)/denom)


def footprint(depth):
    image=s.w.codec.decode(depth)
    h=(v.CAM[2]-image.astype(float))*1000.
    if not np.isfinite(h).all():
        return None
    y,x=np.where(h>5)
    if len(x)==0:
        return None
    return 1000*(v.world_xy(x-v.ROI,y-v.ROI,image[y,x].astype(float))-v.CAM[:2])


def region_inside(points,fits,size):
    # Exact same first-two-axis inclusion as contour_cells.mask_for.
    if points is None or not len(points) or not fits or not np.isfinite(points).all():
        return False
    error=g.slack(points)
    for angle,lo,hi in fits:
        projection=points@g.rotation(angle)
        lo,hi=np.asarray(lo),np.asarray(hi)
        offset=(hi+lo)/2
        bound=3.+(hi-lo)/2
        if ((projection-error).min(0)-offset-bound < -size/2).any():
            return False
        if ((projection+error).max(0)-offset+bound > size/2).any():
            return False
    return True


def upper_mass(masses,delta,cop,inside,com):
    result=a.solve(masses,delta,cop,inside)
    if result["reason"]!="valid":
        return dict(vote=None,upper=None,reason=result["reason"])
    target,neighbor=np.asarray(delta,dtype=float)
    rel=neighbor-target
    length=float(np.linalg.norm(rel))
    unit=rel/length
    error=float(np.abs(unit).sum())
    thi=float(target@unit+error+com)
    nlo=float(neighbor@unit-error)
    nhi=float(neighbor@unit+error)
    clo=float(np.asarray(cop)@unit-error)
    if nlo<=thi:
        return dict(vote=None,upper=None,reason="overlap")
    bound=(max(masses)+4)*float(np.clip((nhi-clo)/(nhi-thi),0,1))
    return dict(vote=True if bound<145 else None,upper=bound,
                reason="valid" if bound<145 else "uncertainty")


def sensor(frame,job,device,i,size):
    keys=[*job[:5],None,None]
    keys[3]+=i*2000
    raw=[[p[:3] for p in step] for step in frame["contacts"]]
    pose=[*device["origin"],device["angle"]]
    scale=s.w.integrate(s.w.pack(raw),pose,size)
    obs=r.table_scale.decide(*r.table_scale.sample(dict(args=keys,scale=scale),"stress"),800)
    mass=obs["estimate"] if obs["light"] is not None else None
    raw,_,_=s.w.pack(raw[t.WINDOW])
    xy=(raw[:,:2]-v.CAM[:2])*1000
    local=(xy-device["origin"])@g.rotation(device["angle"])
    mask=np.max(np.abs(local),axis=1)<=size/2
    weight=raw[mask,2]
    if not weight.sum()>0:
        return mass,None,None
    center=np.average(xy[mask],axis=0,weights=weight)
    jitter=np.random.default_rng([9900,job[4]+i*1000000]).uniform(-.5,.5,2)
    loss=float((raw[:,2].sum()-weight.sum())/len(frame["contacts"][t.WINDOW]))
    return mass,center+jitter,loss


def evaluate(row,device,prior):
    job=row["job"]
    before,after=row["before"],row["after"]
    fits=device["results"]["calibrated"]
    first,second=[a.observe(z["depth"],16.,fits) for z in (before,after)]
    visible=first is not None and second is not None
    delta=second[0]-first[0] if visible else None
    relative=float(np.linalg.norm(delta[1]-delta[0])) if visible else None
    points=[footprint(z["depth"]) for z in (before,after)]
    out=dict(job=job,relative_mm=relative,sizes={})
    for size in SIZES:
        inside=visible and all(region_inside(p,fits,size) for p in points)
        x,y=[sensor(z,job,device,i,size) for i,z in enumerate((before,after))]
        masses=[x[0],y[0]]
        center=None if x[1] is None or y[1] is None else y[1]-x[1]
        loss=max(x[2] or 0,y[2] or 0)
        moment=a.solve(masses,delta,center,inside)
        bounds={k:upper_mass(masses,delta,center,inside,d) for k,d in BOUNDS.items()}
        out["sizes"][str(size)]=dict(inside=inside,masses=masses,lost=loss,
                 moment=moment["protected"],moment_reason=moment["reason"],
                 estimate=moment["estimate"],bounds=bounds)
    base=out["sizes"]["104"]
    # The prior archive is used only to verify exact replay; never to select votes.
    if (base["inside"]!=prior["inside"] or base["masses"]!=prior["masses"] or
        base["lost"]!=prior["lost"] or base["moment"]!=prior["moment"] or
        base["moment_reason"]!=prior["moment_reason"] or base["estimate"]!=prior["estimate"] or
        base["bounds"]["arbitrary"]!={"vote":prior["bounded"],"upper":prior["upper"],"reason":prior["bound_reason"]}):
        raise ValueError(f"104 mm parity failed: {job}")
    out["stable"]=not (prior["post_contact_steps"]>0 or prior["post_external"]>0 or prior["post_velocity"]>.002)
    return out


def load_cases(source,manifest):
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.iterdir()) if p.is_file()}
    if files!=manifest:
        raise ValueError("input hash mismatch")
    prior=json.loads((source/"summary.json").read_text())["cases"]
    rows=[z for p in sorted(source.glob("[0-9]*.xz")) for z in json.loads(lzma.decompress(p.read_bytes()))]
    expected=[["dev",shape,w,h,seed,mass,scene,n,offset,arm] for seed in SEEDS
              for shape,w,h in (("box",37,46),("cylinder",43,52))
              for scene in ("gap","press") for mass,n in q.PAIRS[:2] for offset in (-4,0,4) for arm in ARMS]
    if [x["job"] for x in rows]!=expected:
        raise ValueError("cohort mismatch")
    if len(prior)!=len(rows):
        raise ValueError("summary coverage mismatch")
    for row,record in zip(rows,prior,strict=True):
        if row["job"]!=[*record["args"],record["neighbor_g"],record["offset"],record["arm"]]:
            raise ValueError("summary order mismatch")
    return rows,prior


def summary(cases):
    out={}
    for size in map(str,SIZES):
        metrics={}
        for arm in ("all",*ARMS):
            group=[x for x in cases if arm=="all" or x["job"][-1]==arm]
            def count(key):
                pairs=[(x["job"][5], x["sizes"][size]) for x in group]
                def vote(z):
                    return z["moment"] if key=="moment" else z["bounds"][key]["vote"]
                c=r.table_scale.counts([(m,vote(z)) for m,z in pairs])
                c["partial"]=sum(z["lost"]>5 and vote(z) is True for _,z in pairs)
                c["unstable"]=sum(not x["stable"] and vote(x["sizes"][size]) is True for x in group)
                return c
            metrics[arm]=dict(n=len(group),inside=sum(x["sizes"][size]["inside"] for x in group),
                relative40=sum(x["relative_mm"] is not None and x["relative_mm"]>=40 for x in group),
                usable40=sum(x["sizes"][size]["inside"] and x["relative_mm"] is not None and x["relative_mm"]>=40 for x in group),
                loss5=sum(x["sizes"][size]["lost"]>5 for x in group),
                **{k:count(k) for k in ("moment",*BOUNDS)})
        out[size]=metrics
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("replay","verify"))
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--root",type=Path,default=ROOT)
    opt=parser.parse_args()
    manifest=json.loads((opt.root/"input.sha256.json").read_text())
    rows,prior=load_cases(opt.source,manifest)
    probe=json.loads(lzma.decompress((g.ROOT/"probe.xz").read_bytes()))
    devices={k:g.hardware(probe,k) for k in SEEDS}
    if not all(g.valid_device(d) for d in devices.values()):
        raise ValueError("invalid existing device")
    cases=[evaluate(x,devices[x["job"][4]],p) for x,p in zip(rows,prior,strict=True)]
    results=dict(cases=cases,groups=summary(cases),analytic={
        k:dict(axis_mm=nominal_min_length(d),diagonal_mm=nominal_min_length(d,math.sqrt(2))) for k,d in BOUNDS.items()})
    data=json.loads(json.dumps(results,allow_nan=False))
    path=opt.root/"summary.json"
    if opt.action=="verify":
        if data!=json.loads(path.read_text()):
            raise ValueError("replay drift")
    else:
        with path.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
    print(json.dumps({"groups":data["groups"],"analytic":data["analytic"]},indent=2))


if __name__=="__main__":
    main()
