"""Retrospective test of a delivered low-load history followed by asymmetric load."""
import argparse
from pathlib import Path

from robot_grasp.so101 import contact_closure as a
from robot_grasp.so101 import joint_replication as j

MODES = ("closure","joint","asymmetric","history","both")
SOURCES = {"alpha35": (a.c.ROOT,a.c.jobs), "alpha36": (a.ROOT,a.jobs),
           "alpha38": (Path("experiments/joint_replication"),j.jobs)}


def detect(place, ref):
    hits = dict.fromkeys(MODES)
    low = []
    if ref is None:
        return hits
    for p in place:
        forces = p["force_N"]
        source = p["source"]
        unloaded = max(forces)<.25
        asymmetric = min(forces)<.25 and max(forces)>2
        recent = (len(low)>=2 and 0<source-low[-1]<=80 and 0<low[-1]-low[-2]<=20)
        if ref-p["opening_mm"]>=3:
            flags = (True,unloaded,unloaded or asymmetric,unloaded or recent,
                     unloaded or (recent and asymmetric))
            for mode, ok in zip(MODES,flags):
                if ok and hits[mode] is None:
                    hits[mode] = p["usable"]
        low = (low+[source])[-2:] if unloaded else []
    return hits


def score(row):
    x = a.c.score(row)
    if "lanes" not in x:
        return x
    info = row["runs"][0]["intervention"]
    deadline = info["planned"]["place"]
    x["abort_lead"] = 2*(deadline+1-info["abort"]["step"]) if info["abort"] else None
    for k, lane in x["lanes"].items():
        src = lane["reference_fallback"]
        ref = lane[src]["ref_mm"] if src!="missing" else None
        hits = detect(lane["place"],ref)
        old = a.first_hits(lane["place"],ref)
        if any(hits[m]!=old[m] for m in ("closure","joint")):
            raise ValueError("baseline mismatch")
        times = {m:2*(deadline+1-hit) if hit is not None else None for m,hit in hits.items()}
        x["lanes"][k] = dict(base=lane["existing_lead_ms"],ref=src,**times)
    return x


def compare(cases,group,lanes):
    rows = [x for x in cases if x["group"]==group]
    result = dict(n=len(rows))
    for mode in MODES:
        flags, short, extra, lost = [], [], [], []
        for x in rows:
            current, late = j.outcome(x,mode,lanes)
            previous, _ = j.outcome(x,"joint",lanes)
            if current:
                flags.append(x["args"])
            if late:
                short.append(x["args"])
            if current and not previous:
                extra.append(x["args"])
            if previous and not current:
                lost.append(x["args"])
        result[mode] = dict(count=len(flags),short=short,extra=extra,lost=lost)
    return result


def summarize(source):
    root, jobs = SOURCES[source]
    rows = a.c.read(root/"holdout")
    if sorted(tuple(x["args"]) for x in rows)!=sorted(jobs("holdout")):
        raise ValueError("unexpected source cohort")
    cases = [score(row) for row in rows]
    result = {name:{g:compare(cases,g,lanes) for g in ("failed","released","alarm")}
              for name,lanes in j.LANES.items()}
    return dict(**result,cases=cases)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    opt = parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    for source in SOURCES:
        a.c.d.f.live.m.write(opt.out/(source+".json"),summarize(source))
