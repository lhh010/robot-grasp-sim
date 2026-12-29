"""Trace actual object motion and delivered packets on all alpha.22 triggers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path
from unittest.mock import patch

import numpy as np

from robot_grasp.so101 import relief_amplitude as amp

ROOT = Path("experiments/relief_amplitude")
COLS = ("step","xy_mm","rise_mm","angle_deg","gap_mm","left_N","right_N","desk_N")


def sources():
    for row in json.loads(lzma.decompress((ROOT/"history.json.xz").read_bytes())):
        yield "history",row
    for split in amp.SIZES:
        for case in json.loads((ROOT/split/"summary.json").read_bytes())["details"]:
            args = case["args"]
            _,shape,w,h,seed,_ = args
            i = amp.SIZES[split].index((w,h))
            j = amp.SEEDS[split].index(seed)//2*2
            rows = json.loads(lzma.decompress((ROOT/split/shape/f"{i}-{j:02}.json.xz").read_bytes()))
            row, = [x for x in rows if x["args"]==args]
            yield split,row


class Observer(amp.Trial):
    def measure_grip(self,obs,paths,mode):
        self.observed = []
        result = super().measure_grip(obs,paths,mode)
        result["observed"] = self.observed
        return result

    def choose(self,n,q,qd):
        if self.relief["candidate"] is None:
            self.quat0 = self.d.joint("cube_free").qpos[3:].copy()
        return super().choose(n,q,qd)

    def contact_sample(self,phase):
        forces,desk,bad = super().contact_sample(phase)
        if self.relief["candidate"]:
            q = self.d.joint("cube_free").qpos
            angle = 2*np.arccos(np.clip(abs(q[3:]@self.quat0),0.,1.))
            delta = 1000*(q[:3]-self.start_xyz)
            self.observed.append([self.steps,float(np.linalg.norm(delta[:2])),float(delta[2]),
                float(np.degrees(angle)),float(self.arm.opening()*1000),*map(float,forces),float(desk)])
        return forces,desk,bad


def collect(job):
    i,row,out = job
    # Each worker has a private interpreter. Restore the frozen class even on error.
    with patch.object(amp,"Trial",Observer):
        rerun = amp.simulate(tuple(row["args"]))
    samples = [r.pop("observed") for r in rerun["runs"]]
    if amp.c.canonical(rerun)!=amp.c.canonical(row):
        raise ValueError(f"observer divergence {row['args']}")
    payload = dict(args=row["args"],columns=COLS,samples=samples,
                   hashes=[x["trajectory"] for x in rerun["runs"]])
    (out/f"{i:02}.json.xz").write_bytes(lzma.compress(amp.c.canonical(payload),preset=3))


def opportunities(args,trace,after,end):
    detector = amp.v.Detector(args,amp.g.RULE)
    first = pair = None
    for i,t in enumerate(trace):
        step = t[0]+21
        if step>end:
            break
        if t[0]<=after or not detector.keep[i]:
            continue
        window = amp.g.recent(detector,trace[:i+1],step-1,after)
        if window and first is None:
            first = dict(step=step,packet=window[-1])
        if len(window)>=2:
            pair = dict(step=step,packets=window[-2:])
            break
    return first,pair


def analyze(args,run,samples):
    n = run["relief"]["candidate"]["step"]
    end = run["steps"]
    if [x[0] for x in samples]!=list(range(n,end+1)):
        raise ValueError("incomplete timeline")
    arr = np.asarray(samples)
    if arr.shape!=(end-n+1,len(COLS)) or not np.isfinite(arr).all():
        raise ValueError("invalid sample")
    motion = run["motion"]
    if (max(arr[:,1])!=motion["xy_mm"] or max(0.,max(arr[:,2]))!=motion["rise_mm"]):
        raise ValueError("motion mismatch")
    trace = run["telemetry"]["trace"]
    for p in trace:
        if p[0]>=n:
            x = samples[p[0]-n]
            if [round(x[5],6),round(x[6],6)]!=p[2:4]:
                raise ValueError("contact does not match telemetry")
    def crossing(limit):
        return next((x[0] for x in samples if max(x[1:3])>limit),None)
    onset,mid,breach = map(crossing,(.5,1.,2.))
    first,pair = opportunities(args,trace,n,end)
    later = opportunities(args,trace,onset,end)[0] if onset is not None else None
    def lead(event):
        return None if breach is None or event is None else 2*(breach-event["step"])
    return dict(start=n,onset=onset,mid=mid,breach=breach,first=first,pair=pair,after_onset=later,
                first_lead_ms=lead(first),pair_lead_ms=lead(pair),after_onset_lead_ms=lead(later),
                peak_angle_deg=float(max(arr[:,3])),released=run["released"],safe=amp.v.safe(run))


def summarize(folder):
    rows = []
    for i,(split,row) in enumerate(sources()):
        amp.verify(row)
        data = json.loads(lzma.decompress((folder/f"{i:02}.json.xz").read_bytes()))
        if (data["args"]!=row["args"] or data["columns"]!=list(COLS)
                or data["hashes"]!=[x["trajectory"] for x in row["runs"]]):
            raise ValueError("wrong archive identity")
        outcomes = {mode:analyze(row["args"],x,s) for mode,x,s in zip(
            amp.MODES,row["runs"],data["samples"],strict=True)}
        rows.append(dict(source=split,args=row["args"],outcomes=outcomes))
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.read:
        tasks = [(i,row,args.out) for i,(_,row) in enumerate(sources())]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(collect,tasks))
    amp.f.live.m.write(args.out/"summary.json",summarize(args.read or args.out))
