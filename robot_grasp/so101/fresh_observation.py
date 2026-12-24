"""R4b stationary single retry with genuine source capture provenance."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
# Windows Python 3.12 monotonic_ns can assign equal ticks to successive renders.
from time import perf_counter_ns
from unittest.mock import patch
import json
import mujoco as mj
import numpy as np
from robot_grasp.so101 import terminal_yaw as yaw

vision,depth=yaw.vision,yaw.depth
SOURCES=tuple(f"{stage}:{cam}" for stage in ("cup","obstacle") for cam in depth.CAMERA_NAMES)
SEEDS={"dev":tuple(range(5791000,5791004)),"holdout":tuple(range(5790100,5790112))}
MODES=("clean","stop","retry","persistent")
FLAGS=("collision","damage","neighbor","early_mug_contact")

@dataclass(frozen=True)
class Frame:
    source:str
    seq:int
    ns:int
    depth_sha:str
    world_sha:str

def valid_frames(records,previous=None):
    if tuple(f.source for f in records)!=SOURCES:return False
    if any(f.seq<=0 or f.ns<=0 for f in records):return False
    if any(b.seq<=a.seq or b.ns<=a.ns for a,b in zip(records,records[1:])):return False
    if previous is not None:
        if not valid_frames(previous):return False
        if records[0].seq<=previous[-1].seq or records[0].ns<=previous[-1].ns:return False
        if any(b.seq<=a.seq or b.ns<=a.ns for a,b in zip(previous,records)):return False
    return True

def accepted(result,records,previous=None):
    est,_,_,fit=result
    return est is not None and fit is not None and fit[0] in ("empty","box") and valid_frames(records,previous)

def retryable(result,records):
    est,_,views,fit=result
    return bool(est is not None and views is not None and fit is not None and
                fit[0].startswith("unknown") and views[0][0] in ("empty","box")
                and views[1][0]=="unknown_missing_depth" and valid_frames(records))

def select(capture,allow_retry):
    first,frames=capture()
    if accepted(first,frames):return first,"first"
    if allow_retry and retryable(first,frames):
        second,fresh=capture()
        if accepted(second,fresh,frames):return second,"retry"
        return reject(second),"refused retry"
    return reject(first),"refused first"

def reject(result):
    est,why,views,fit=result
    if est is None:return result
    if fit is not None and fit[0].startswith("unknown"):return result
    return est,why,views,("unknown_freshness",None)

def state_digest(env):
    spec=mj.mjtState.mjSTATE_INTEGRATION
    values=np.empty(mj.mj_stateSize(env.m,spec))
    mj.mj_getState(env.m,env.d,values,spec)
    return sha256(values.tobytes()).hexdigest()

def hash_array(a):return sha256(np.asarray(a).tobytes()).hexdigest()
def pack_result(result):
    est,why,views,fit=result
    def box(x):return None if x is None else [x[0],None if x[1] is None else asdict(x[1])]
    return dict(estimate=None if est is None else asdict(est),why=why,
                views=None if views is None else [box(v) for v in views],fit=box(fit))

class Observer:
    def __init__(self,env,renderer,c,seed,mode):
        self.e=env;self.renderer=renderer;self.c=c;self.seed=seed;self.mode=mode
        self.attempts=[];self.seq=0;self.commands=0;self.authorized=False
        self.resets=0;self.ignored_resets=0
    def step(self,actual,*args,**kw):
        self.commands+=1
        if not self.authorized:raise RuntimeError("arm step before observation authorization")
        return actual(*args,**kw)
    def run(self):
        original_set=vision.set_fixture;original_render=vision.render
        original_set(self.e,self.c.scene,self.seed);self.resets+=1
        initial=state_digest(self.e);start_ns=perf_counter_ns()
        def redundant(e,scene,seed):
            if e is not self.e or scene!=self.c.scene or seed!=self.seed or state_digest(e)!=initial:
                raise RuntimeError("fixture changed before observation")
            self.ignored_resets+=1
        def capture():
            k=len(self.attempts)
            blank=self.mode in ("stop","retry","persistent") and (k==0 or self.mode=="persistent")
            frames=[]
            t0=perf_counter_ns()
            def render(e,renderer,cam):
                if e is not self.e or renderer is not self.renderer or state_digest(e)!=initial:
                    raise RuntimeError("nonstationary acquisition")
                idx=len(frames)
                if idx>=len(SOURCES) or SOURCES[idx].split(":",1)[1]!=cam:raise RuntimeError("unexpected camera order")
                d,w=original_render(e,renderer,cam)
                self.seq+=1
                frames.append(Frame(SOURCES[idx],self.seq,perf_counter_ns(),hash_array(d),hash_array(w)))
                return d,w
            with patch.object(vision,"set_fixture",redundant),patch.object(vision,"render",render):
                result=depth_observe(self.e,self.renderer,self.c,self.seed,blank=blank)
            if state_digest(self.e)!=initial or self.commands:raise RuntimeError("observation altered integration state")
            self.attempts.append(dict(frames=[asdict(f) for f in frames],blank=blank,
                                      result=pack_result(result),elapsed_ns=perf_counter_ns()-t0,state=initial))
            return result,frames
        result,decision=select(capture,allow_retry=self.mode in ("retry","persistent"))
        self.authorized=decision in ("first","retry")
        self.audit=dict(initial_state=initial,final_state=state_digest(self.e),observation_steps=self.commands,
                        attempts=self.attempts,decision=decision,authorized=self.authorized,
                        result=pack_result(result),elapsed_ns=perf_counter_ns()-start_ns,
                        fixture_initializations=self.resets,redundant_resets_skipped=self.ignored_resets)
        return result

depth_observe=depth.observe_pose_and_box

def run_mode(item,weights,mode):
    ctx={}
    with ExitStack() as stack:
        def observe(env,renderer,c,seed):
            o=Observer(env,renderer,c,seed,mode)
            ctx["observer"]=o
            stack.enter_context(patch.object(env.arm,"step",partial(o.step,env.arm.step)))
            return o.run()
        stack.enter_context(patch.object(depth,"observe_pose_and_box",observe))
        out=yaw.job(item,weights,"holdout")
    o=ctx["observer"];o.audit["total_arm_steps"]=o.commands
    if not o.authorized and (o.commands or any(l["attempted"] for l in out["lanes"].values())):
        raise RuntimeError("refused observation attempted motion")
    return out,o.audit

def compact(out):
    # Preserve all selected path hashes and exact lane scoring; large rejected candidate
    # geometry records are summarized by hash (compared exactly before compaction).
    d={k:v for k,v in out.items() if k!="candidates"}
    if "candidates" in out:
        d["candidate_digest"]=sha256(json.dumps(out["candidates"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return d

def run_one(item,weights,split):
    c,s=item
    reference=yaw.job(item,weights,"holdout")
    lanes={"reference":compact(reference)};audits={}
    for mode in MODES:
        out,audit=run_mode(item,weights,mode)
        if mode=="clean" and out!=reference:raise RuntimeError("no-fault exact route/score parity failed")
        lanes[mode]=compact(out);audits[mode]=audit
    return dict(case=c.name,seed=s,obstacle=bool(c.scene.neighbor),lanes=lanes,audits=audits,clean_exact=True)

def summary(rows,split):
    want={(c.name,s) for c in yaw.old.CASES for s in SEEDS[split]}
    if len(rows)!=len(want) or {(r["case"],r["seed"]) for r in rows}!=want:raise ValueError("incomplete cohort")
    overall={k:{n:Counter() for n in ("baseline","extension")} for k in ("reference",*MODES)}
    cases={};observations={k:Counter() for k in MODES};changes=[]
    for r in rows:
        stat=cases.setdefault(r["case"],{k:{n:Counter() for n in ("baseline","extension")} for k in overall})
        if not r["clean_exact"]:raise ValueError("clean not exact")
        ref=r["lanes"]["reference"];stop=r["lanes"]["stop"]
        for k in overall:
            for n in ("baseline","extension"):
                l=r["lanes"][k]["lanes"][n];a=ref["lanes"][n];b=stop["lanes"][n]
                s=dict(n=1,attempted=l["attempted"],strict=l["strict_body_clean"],regression=a["strict_body_clean"] and not l["strict_body_clean"])
                s.update({f:bool(l.get(f)) for f in FLAGS})
                s.update({"new_vs_clean_"+f:bool(l.get(f)) and not bool(a.get(f)) for f in FLAGS})
                s.update({"new_vs_stop_"+f:bool(l.get(f)) and not bool(b.get(f)) for f in FLAGS})
                s["rescue_vs_stop"]=l["strict_body_clean"] and not b["strict_body_clean"]
                overall[k][n].update(s);stat[k][n].update(s)
        for k,a in r["audits"].items():
            o=observations[k];frames=sum(len(t["frames"]) for t in a["attempts"])
            fit=a["result"]["fit"];false_empty=bool(a["authorized"] and r["obstacle"] and fit is not None and fit[0]=="empty")
            o.update(n=1,attempts=len(a["attempts"]),frames=frames,retried=len(a["attempts"])==2,
                     authorized=a["authorized"],refused=not a["authorized"],false_empty=false_empty,
                     pre_steps=a["observation_steps"],refused_steps=0 if a["authorized"] else a["total_arm_steps"],
                     state_change=a["initial_state"]!=a["final_state"],resets=a["fixture_initializations"],
                     skipped_resets=a["redundant_resets_skipped"])
        if r["lanes"]["retry"]!=ref:
            changes.append(dict(seed=r["seed"],case=r["case"],ref_status=ref["status"],retry_status=r["lanes"]["retry"]["status"]))
    e=overall["retry"]["extension"]
    safe=not any(observations[k][f] for k in MODES for f in ("false_empty","pre_steps","refused_steps","state_change"))
    persistent_safe=observations["persistent"]["authorized"]==0 and observations["stop"]["authorized"]==0
    good=safe and persistent_safe and e["rescue_vs_stop"]>=1 and not changes and not any(e[f] for f in
        ("regression",*("new_vs_clean_"+f for f in FLAGS),*("new_vs_stop_"+f for f in FLAGS)))
    return dict(overall=overall,cases=cases,observations=observations,retry_different_from_clean=changes,admit=bool(good) if split=="dev" else None)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("split",choices=SEEDS)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--workers",type=int,default=6)
    p.add_argument("--dev-summary",type=Path);p.add_argument("--read",type=Path,nargs="+");a=p.parse_args()
    if a.split=="holdout" and (a.dev_summary is None or not json.loads(a.dev_summary.read_text())["admit"]):
        p.error("holdout requires admitted frozen development")
    a.out.mkdir(parents=True,exist_ok=True)
    if a.read:rows=[r for f in a.read for r in yaw.old.read(f)]
    else:
        with np.load(yaw.base.OUT/"actors.npz",allow_pickle=False) as f:fn=partial(run_one,weights=dict(f),split=a.split)
        with ProcessPoolExecutor(a.workers,mp_context=get_context("spawn")) as pool:
            rows=list(pool.map(fn,[(c,s) for s in SEEDS[a.split] for c in yaw.old.CASES]))
        yaw.base.write_json(a.out/"rows.json",rows)
    yaw.base.write_json(a.out/"summary.json",summary(rows,a.split))
if __name__=="__main__":main()
