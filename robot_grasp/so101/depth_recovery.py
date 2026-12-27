"""Bounded observation retries for incomplete registered depth frames."""
import argparse
import base64
from pathlib import Path

import numpy as np

from robot_grasp.so101 import contour_tactile as c

q = c.q
vision = q.vision
ROI = np.s_[vision.ROI:-vision.ROI,vision.ROI:-vision.ROI]
CASES = ("clean","transient","strips","sparse","permanent","motion")
MODES = ("single","retry","fusion")
FPS = 30.


def valid(image):
    return np.isfinite(image) & (image>0)


class Observer:
    """Accumulate registered samples only while overlapping depths agree."""
    def __init__(self,mode):
        if mode not in MODES:
            raise ValueError("unknown recovery mode")
        self.mode = mode
        self.limit = 1 if mode=="single" else 3
        self.image = None
        self.history = []
        self.candidate = None
        self.finished = False

    def observe(self,depth):
        if self.finished:
            raise RuntimeError("observation budget closed")
        if depth.shape!=(vision.PIXELS,vision.PIXELS):
            raise ValueError("incorrect depth resolution")
        roi = depth[ROI]
        current = valid(roi)
        reset = False
        if self.mode=="fusion" and self.image is not None:
            previous = self.image[ROI]
            overlap = valid(previous) & current
            reset = not overlap.any() or bool(np.any(np.abs(previous[overlap]-roi[overlap])>.001))
            if reset:
                self.image = depth.copy()
            else:
                previous[current] = roi[current]
        else:
            self.image = depth.copy()
        missing = int((~valid(self.image[ROI])).sum())
        status = "invalid_roi"
        if not missing:
            original = vision.propose(self.image)
            result,_ = q.contour_plan(self.image,original)
            self.candidate = q.selected(result)[1]
            status = result["status"] if self.candidate else "no_candidate"
        self.history.append(dict(missing=missing,observed=int(current.sum()),reset=reset,status=status))
        self.finished = self.candidate is not None or len(self.history)>=self.limit
        return self.candidate


def masked(clean,case,frame,rng):
    image = clean.copy()
    mid = vision.PIXELS//2
    if case=="sparse":
        roi = image[ROI]
        roi[rng.random(roi.shape)<.01] = 0.
    elif case in ("strips","motion") and not (case=="motion" and frame==2):
        x = mid+(0,-64,64)[frame]
        image[:,x-24:x+24] = 0.
    elif case=="permanent" or (case=="transient" and frame==0):
        image[:,mid-24:mid+24] = 0.
    elif case not in CASES:
        raise ValueError("unknown mask")
    return image


def decode(row):
    return np.frombuffer(base64.b64decode(row["depth"],validate=True),dtype="<f4").reshape(
        vision.PIXELS,vision.PIXELS)


def episode(row,following,case,mode,images):
    obs = row["input"]
    rng = np.random.default_rng([6140,obs["seed"],int(obs["identity"].split("_")[-1])])
    observer = Observer(mode)
    for frame in range(observer.limit):
        reference = following if case=="motion" and frame>0 else row
        clean = images[reference["input"]["depth_sha256"]]
        observer.observe(masked(clean,case,frame,rng))
        if observer.finished:
            break
    accepted = observer.candidate is not None
    matching = accepted and np.array_equal(observer.image[ROI],clean[ROI]) and (
        observer.candidate==reference["input"]["candidate"])
    return dict(seed=obs["seed"],identity=obs["identity"],scene_seed=reference["input"]["seed"],
                case=case,mode=mode,accepted=accepted,matching=matching,frames=frame+1,
                history=observer.history)


def describe(rows):
    return dict(n=len(rows),accepted=sum(r["accepted"] for r in rows),
                mismatch=sum(r["accepted"] and not r["matching"] for r in rows),
                rejected=sum(not r["accepted"] for r in rows),
                resets=sum(f["reset"] for r in rows for f in r["history"]),
                extra_ms=float(np.mean([r["frames"]-1 for r in rows])*1000/FPS),
                combined=float(np.mean([r["combined"] for r in rows])),
                fixed=float(np.mean([r["fixed"] for r in rows])))


def evaluate(split,shape):
    folder = c.ROOT/split
    rows = c.p.cal.load(folder/shape)
    c.validate(rows,split,shape)
    images = {r["input"]["depth_sha256"]:decode(r) for r in rows}
    index = {(r["input"]["identity"],r["input"]["seed"]):r for r in rows}
    models = c.s.frozen()
    rates = {}
    for k,r in index.items():
        trials = [c.m.score(case,models)["results"] for case in c.m.cases([r],c.s.PHYSICS)]
        rates[k] = {label:float(np.mean([t[policy]["means"]["strict"] for t in trials]))
                    for label,policy in (("fixed","boost100"),("combined","combined"))}
    records = []
    seeds = list(c.SEEDS[split])
    for (name,seed),row in index.items():
        following = index[name,seeds[(seeds.index(seed)+1)%len(seeds)]]
        for case in CASES:
            for mode in MODES:
                r = episode(row,following,case,mode,images)
                r.update(rates[name,r["scene_seed"]] if r["matching"] else dict(combined=0.,fixed=0.))
                records.append(r)
    table = {case:{mode:describe([r for r in records if r["case"]==case and r["mode"]==mode])
                   for mode in MODES} for case in CASES}
    def rate(seed,mode):
        return np.mean([r["combined"] for r in records if
                        r["case"]=="strips" and r["seed"]==seed and r["mode"]==mode])
    delta = np.array([rate(seed,"fusion")-rate(seed,"retry") for seed in seeds])
    ix = np.random.default_rng(6141).integers(len(seeds),size=(10000,len(seeds)))
    return dict(groups=table,delta=float(delta.mean()),
                interval=np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist(),records=records)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=c.DIMS,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    c.m.write(args.out/"summary.json",{shape:evaluate(args.split,shape) for shape in c.s.SHAPES})
