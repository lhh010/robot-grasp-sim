"""Independent frozen edge fallback validation with paired live stationary execution."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from robot_grasp.so101 import edge_reset as e

live,q,p,s,r=e.live,e.q,e.p,e.s,e.r
vision=q.vision
DIMS={"dev":((35,35,32),(47,47,48)),
      "holdout":((31,31,28),(39,39,36),(45,45,43),(51,51,54),(55,55,58))}
SEEDS={"dev":range(6171000,6171005),"holdout":range(6170100,6170112)}
STRESS=("visible_xy05","visible_xy2","visible_z2","bias2",
        "hidden_xy2_all","hidden_xy2_four","hidden_z2_all","permanent")
SHAPES=s.SHAPES
VIS=("strict","edge")
POLICIES=("strict_fixed","strict_combined","edge_fixed","edge_combined","clean_fixed")


def encode(x):
    return base64.b64encode(np.asarray(x,dtype="<f4").tobytes()).decode()


def decode(x):
    return np.frombuffer(base64.b64decode(x,validate=True),dtype="<f4").reshape(vision.PIXELS,vision.PIXELS)


def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def observe_plan(frames,proposal=e.proposal):
    observer=r.Observer("fusion")
    for i,f in enumerate(frames):
        observer.observe(f)
        if observer.finished:
            break
    if not observer.finished:
        raise ValueError("incomplete observation sequence")
    strict=dict(candidate=observer.candidate,frame=i,image=observer.image,resets=[h["reset"] for h in observer.history])
    if strict["candidate"] is not None:
        return strict,strict
    if len(frames)!=3:
        raise ValueError("fallback only at full budget")
    image,resets=e.fuse(frames)
    edge=dict(candidate=proposal(image),frame=2,image=image,resets=[False,*resets])
    return strict,edge


def freshness(plan,frames,clean):
    i=plan["frame"]
    last=frames[i][r.ROI]
    truth=clean[i][r.ROI]
    image=plan["image"][r.ROI]
    fresh=r.valid(last)
    fg=r.valid(image)&(vision.CAM[2]-image>.005)
    fg_truth=r.valid(truth)&(vision.CAM[2]-truth>.005)
    changed=np.abs(clean[0][r.ROI]-truth)>.001
    candidate=plan["candidate"]
    contact=[]
    if candidate is not None and fg.any():
        v,u=np.nonzero(fg)
        xy=vision.world_xy(u,v,image[v,u].astype(float))
        yaw=np.deg2rad(candidate["yaw_deg"])
        span=xy@np.array([-np.sin(yaw),np.cos(yaw)])
        for k in (span<=span.min()+.002,span>=span.max()-.002):
            contact.append(float(fresh[v[k],u[k]].mean()) if k.any() else None)
    covered=int((changed&fresh).sum())
    return dict(fresh_roi_fraction=float(fresh.mean()),
                fresh_observed_foreground_fraction=float(fresh[fg].mean()) if fg.any() else None,
                true_foreground_coverage=float(fresh[fg_truth].mean()) if fg_truth.any() else None,
                stale_foreground=int((fg&~fresh).sum()),
                changed_rays=int(changed.sum()),visible_changed_rays=covered,
                side_fresh_fraction=contact,
                mismatch_pixels=int((r.valid(image)&(np.abs(image-truth)>.001)).sum()))


def describe_plan(plan,frames,clean,proposal=e.proposal):
    i=plan["frame"]
    c=plan["candidate"]
    ref=proposal(clean[i])
    error=live.divergence(c,ref)
    h=abs(c["tcp_z_guess_m"]-ref["tcp_z_guess_m"]) if c and ref else None
    return dict(candidate=c,frame=i,resets=plan["resets"],depth_sha256=sha(plan["image"]),
                error=dict(**error,height_m=h,height_over_1mm=h is not None and h>.001),
                freshness=freshness(plan,frames,clean))


def frames_of(obs,exposures,case,i):
    rng=live.rng_for(obs["seed"],i)
    clean=[r.decode(f) for f in exposures]
    frames=[r.masked(d,case,j,rng) for j,d in enumerate(clean)]
    if any(sha(f)!=x["masked_sha256"] for f,x in zip(frames,exposures)):
        raise ValueError("changed mask")
    return frames,clean


def input_for(obs,plan,exposures):
    f=exposures[plan["frame"]]
    return dict(obs,candidate=plan["candidate"],qpos=f["qpos"],qvel=f["qvel"],
                depth_sha256=sha(plan["image"]),observation=vision.propose(plan["image"]))


def stress_masks(a,b,case):
    first,second=np.ones(a.shape,bool),np.ones(a.shape,bool)
    mid=vision.PIXELS//2
    if case.startswith("hidden"):
        first[vision.ROI+4:vision.ROI+20,vision.ROI+4:vision.ROI+36]=False
        changed=(np.abs(a-b)>.001)
        second[changed]=False
        if case.endswith("four"):
            flips=changed&((vision.CAM[2]-a>.005)!=(vision.CAM[2]-b>.005))
            indices=np.flatnonzero(flips)
            second.flat[indices[:4]]=True
    else:
        first[:,mid-24:mid+24]=False
        x=mid if case=="permanent" else mid-64
        second[:,x-24:x+24]=False
    return first,second


def stress_eval(images):
    a=images["base"]
    results={}
    cache={}
    def proposal(image):
        key=sha(image)
        if key not in cache:
            cache[key]=e.proposal(image)
        return cache[key]
    for case in STRESS:
        key=("xy05" if case=="visible_xy05" else "xy2" if "xy2" in case else
             "z2" if "z2" in case else "bias2" if case=="bias2" else "base")
        b=images[key]
        ref=a if key=="bias2" else b
        ma,mb=stress_masks(a,b,case)
        for setting in ("stationary","stress"):
            x=a if setting=="stationary" else b
            truth=a if setting=="stationary" else ref
            clean=[a,truth,truth]
            frames=[np.where(ma,a,0.).astype("<f4"),np.where(mb,x,0.).astype("<f4")]
            frames.append(frames[1].copy())
            plans=observe_plan(frames,proposal)
            results[case+"_"+setting]={mode:describe_plan(plan,frames,clean,proposal) for mode,plan in zip(VIS,plans)}
    return results


def stress_capture(data,model,renderer):
    qpos=data.qpos.copy()
    qvel=data.qvel.copy()
    a=live.render(data,renderer)
    images={"base":a}
    for label,axis,delta in (("xy05",0,.0005),("xy2",0,.002),("z2",2,.002)):
        data.qpos[:]=qpos
        data.qpos[axis]+=delta
        mj.mj_forward(model,data)
        images[label]=live.render(data,renderer)
    data.qpos[:]=qpos
    data.qvel[:]=qvel
    mj.mj_forward(model,data)
    biased=a.copy()
    biased[vision.CAM[2]-a>.005]+=.002
    images["bias2"]=biased
    return dict(images={k:encode(v) for k,v in images.items()},results=stress_eval(images))


def block(job):
    split,shape,i,j,out=job
    item=vision.Fixture(f"{split}_{i}",shape,DIMS[split][i])
    trial=live.Trial("so101",item);trial.models=s.frozen()
    rows=[]
    for key,setting in s.PHYSICS.items():
        model,data=live.begin(item,key)
        with mj.Renderer(model,height=vision.PIXELS,width=vision.PIXELS) as renderer:
            for seed in SEEDS[split][j:j+2]:
                case=live.CASES[(i+SEEDS[split].index(seed))%len(live.CASES)]
                obs,exposures,hist=live.observe(item,seed,i,case,model,data,renderer)
                frames,clean=frames_of(obs,exposures,case,i)
                strict,edge=observe_plan(frames)
                assert strict["candidate"]==obs["candidate"] and sha(strict["image"])==obs["depth_sha256"]
                assert obs["qpos"]==exposures[strict["frame"]]["qpos"]
                lanes={}
                for mode,plan in zip(VIS,(strict,edge)):
                    if mode=="edge" and strict["candidate"] is not None:
                        continue    # exact unchanged route, not a new execution
                    inp=input_for(obs,plan,exposures)
                    lanes[mode]=dict(input=inp,arms={"so101":p.run_arm(trial,inp,physics={key:setting},grips=live.POLICIES)},physics=key)
                decision=strict["frame"]
                ref=dict(candidate=e.proposal(clean[decision]),frame=decision,image=clean[decision])
                inp=input_for(obs,ref,exposures)
                lanes["clean"]=dict(input=inp,arms={"so101":p.run_arm(trial,inp,physics={key:setting},grips=("boost100",))},physics=key)
                stress=None
                if key==next(iter(s.PHYSICS)):
                    stress=stress_capture(data,model,renderer)
                rows.append(dict(input=obs,case=case,physics=key,exposures=exposures,history=hist,
                                 vision={mode:describe_plan(plan,frames,clean) for mode,plan in zip(VIS,(strict,edge))},
                                 lanes=lanes,stress=stress))
    path=out/shape/f"{item.key}-{j:02}.json.gz"
    path.write_bytes(gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    print(split,shape,i,j,"complete",flush=True)


def collect(split,out,workers):
    jobs=[]
    for shape in SHAPES:
        (out/shape).mkdir(parents=True,exist_ok=True)
        jobs.extend((split,shape,i,j,out) for i in range(len(DIMS[split])) for j in range(0,len(SEEDS[split]),2))
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(block,jobs))


def same_input(saved,replayed):
    # Check positions, orientations and gate outcomes exactly. The measured
    # spans are diagnostics in this fixed-opening experiment.
    return (saved.keys()==replayed.keys()
            and q.matches_archive(replayed["observation"],saved["observation"])
            and same_plan_fields(saved["candidate"],replayed["candidate"],SPAN_FIELDS)
            and all(saved[k]==replayed[k] for k in saved if k not in ("observation","candidate")))


SPAN_FIELDS=("raw_span_m","pixel_expanded_span_m","requested_open_m")


def same_plan_fields(a,b,allowed):
    if a==b:
        return True
    if not isinstance(a,dict) or not isinstance(b,dict) or a.keys()!=b.keys():
        return False
    return all(x==b[k] or (k in allowed and isinstance(x,float) and isinstance(b[k],float)
                           and np.isclose(x,b[k],atol=1e-14,rtol=0)) for k,x in a.items())


def same_plan(saved,replay):
    # Only numeric diagnostics and projected distances can vary across builds.
    # Never relax trigger outcomes, hashes, pose, acceptance, or timestamps.
    if saved==replay:
        return True
    if not same_plan_fields(saved["candidate"],replay["candidate"],SPAN_FIELDS):
        return False
    if not same_plan_fields(saved["error"],replay["error"],("width_m",)):
        return False
    return dict(saved,candidate=replay["candidate"],error=replay["error"])==replay


def check_plans(saved,replay):
    if saved.keys()!=replay.keys() or not all(same_plan(saved[k],v) for k,v in replay.items()):
        raise ValueError("observation plan mismatch")


def validate(rows,split,shape):
    expected={(f"{split}_{i}",seed):dims for i,dims in enumerate(DIMS[split]) for seed in SEEDS[split]}
    keys={(name,seed,key) for name,seed in expected for key in s.PHYSICS}
    assert len(rows)==len(keys) and {(a["input"]["identity"],a["input"]["seed"],a["physics"]) for a in rows}==keys
    models=s.frozen()
    records=[]
    for row in rows:
        obs=row["input"];key=row["physics"];i=int(obs["identity"].split("_")[-1])
        assert obs["shape"]==shape and row["case"]==live.CASES[(i+SEEDS[split].index(obs["seed"]))%5]
        assert tuple(obs["dimensions_mm"])==expected[obs["identity"],obs["seed"]]
        frames,clean=frames_of(obs,row["exposures"],row["case"],i)
        strict,edge=observe_plan(frames)
        if (not same_plan_fields(obs["candidate"],strict["candidate"],SPAN_FIELDS)
                or sha(strict["image"])!=obs["depth_sha256"]):
            raise ValueError("strict fusion replay mismatch")
        assert obs["qpos"]==row["exposures"][strict["frame"]]["qpos"]
        check_plans(row["vision"],{mode:describe_plan(plan,frames,clean) for mode,plan in zip(VIS,(strict,edge))})
        assert set(row["lanes"])==({"strict","clean"} if strict["candidate"] is not None else {"strict","edge","clean"})
        actions={}
        executions=0
        for mode,lane in row["lanes"].items():
            k=obs["identity"],obs["seed"]
            plan=strict if mode=="strict" else edge if mode=="edge" else dict(candidate=e.proposal(clean[strict["frame"]]),frame=strict["frame"],image=clean[strict["frame"]])
            if not same_input(lane["input"],input_for(obs,plan,row["exposures"])):
                raise ValueError("recorded lane differs from depth and decision state")
            assert lane["physics"]==key
            p.validate_pairs([lane],{k:expected[k]},arms=("so101",),physics={key:s.PHYSICS[key]},
                             grips=(.60,) if mode=="clean" else (.60,.60),shape=shape)
            if mode=="clean":
                runs=lane["arms"]["so101"]["values"].get(key,[None])
                if runs[0]:
                    assert runs[0]["mode"]=="boost100" and runs[0]["switch"]==50 and runs[0]["high_steps"]==1850
            else:
                runs=live.verify_runs(lane,models)
            executions+=sum(x is not None for x in runs)
            for name,run in zip(("fixed","combined"),runs):
                actions[mode+"_"+name]=q.b.metrics(run)
        if "edge_fixed" not in actions:
            for name in ("fixed","combined"):
                actions["edge_"+name]=actions["strict_"+name]
        st=row["stress"]
        assert (st is not None)==(key==next(iter(s.PHYSICS)))
        if st:
            images={k:decode(v) for k,v in st["images"].items()}
            assert sha(images["base"])==sha(clean[-1])
            replay=stress_eval(images)
            if st["results"].keys()!=replay.keys():
                raise ValueError("missing stress conditions")
            for name,plans in replay.items():
                check_plans(st["results"][name],plans)
        records.append(dict(identity=obs["identity"],seed=obs["seed"],physics=key,case=row["case"],
                            vision=row["vision"],actions=actions,executions=executions,stress=st["results"] if st else None))
    return records


def totals(rows):
    out={}
    for mode in POLICIES:
        vals=[x["actions"][mode] for x in rows]
        actual=[x for x in vals if not x["reject"]]
        out[mode]={k:sum(int(x[k]) for x in vals) for k in p.flags(None)}
        out[mode].update(mean_executed_Ns=float(np.mean([x["normal_Ns"] for x in actual])) if actual else None,
                         peak_N=max(x["peak_N"] for x in vals))
    pairs={}
    for a,b in (("strict_fixed","edge_fixed"),("strict_combined","edge_combined"),("edge_fixed","edge_combined"),("clean_fixed","edge_fixed")):
        changes=[q.b.regression([x["actions"][a],x["actions"][b]],1,0) for x in rows]
        pairs[a+"_to_"+b]={k:sum(x[k] for x in changes) for k in changes[0]}
    return dict(n=len(rows),executions=sum(x["executions"] for x in rows),policies=out,paired=pairs,
                vision={mode:dict(accepted=sum(x["vision"][mode]["candidate"] is not None for x in rows),
                                  false_accept=sum(x["vision"][mode]["error"]["false_accept"] for x in rows),
                                  height_error=sum(x["vision"][mode]["error"]["height_over_1mm"] for x in rows))
                        for mode in VIS})


def stress_summary(rows):
    records=[x["stress"] for x in rows if x["stress"] is not None]
    return {name:{mode:dict(n=len(records),accepted=sum(x[name][mode]["candidate"] is not None for x in records),
                           false_accept=sum(x[name][mode]["error"]["false_accept"] for x in records),
                           height_error=sum(x[name][mode]["error"]["height_over_1mm"] for x in records),
                           reset=sum(any(x[name][mode]["resets"]) for x in records),
                           stale_fg=sum(x[name][mode]["freshness"]["stale_foreground"] for x in records),
                           changed_rays=sum(x[name][mode]["freshness"]["changed_rays"] for x in records),
                           visible_changed=sum(x[name][mode]["freshness"]["visible_changed_rays"] for x in records))
                  for mode in VIS} for name in records[0]}


def summarize(folder,split):
    report={}
    for shape in SHAPES:
        rec=validate(p.cal.load(folder/shape),split,shape)
        delta=np.array([np.mean([int(x["actions"]["edge_combined"]["strict"])-int(x["actions"]["strict_combined"]["strict"]) for x in rec if x["seed"]==seed]) for seed in SEEDS[split]])
        ix=np.random.default_rng(6171).integers(len(delta),size=(10000,len(delta)))
        report[shape]=dict(all=totals(rec),by_mask={k:totals([x for x in rec if x["case"]==k]) for k in live.CASES},
                           stress=stress_summary(rec),strict_delta_seed_interval=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())
    return dict(shapes=report,model_sha256=s.DIGEST)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=DIMS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--collect",action="store_true")
    group.add_argument("--read",type=Path)
    parser.add_argument("--workers",type=int,default=7)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.collect:
        collect(a.split,a.out,a.workers)
    live.m.write(a.out/"summary.json",summarize(a.read or a.out,a.split))


if __name__=="__main__":
    main()
