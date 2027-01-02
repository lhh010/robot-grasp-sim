"""Historical paired ablation on the original alpha.98 observations."""
import argparse
import hashlib
import json
import lzma
from pathlib import Path

from robot_grasp.so101 import target_order as base

ROOT = Path("experiments/order_ablation")
VIEWS = ("front", "top", "retry")
RULES = ("fixed", "filter", "rank")
PAIRS = [(f"{v}_{a}", f"{v}_{b}") for v in VIEWS
         for a,b in (("fixed","filter"),("filter","rank"))] + [("retry_rank","top_rank")]


def choose(fits, rule):
    if rule not in RULES:
        raise ValueError(rule)
    candidates = [i for i,c in enumerate(fits) if c is not None]
    if rule != "fixed":
        candidates = [i for i in candidates if fits[i]["margin"]>=.003 and fits[i]["top"]<=.046]
    if rule == "rank":
        candidates.sort(key=lambda i:-fits[i]["margin"])
    return candidates[0] if candidates else None


def decide(read, view, rule):
    if view not in VIEWS:
        raise ValueError(view)
    attempts = []
    for key in (("front","top") if view=="retry" else (view,)):
        fits = read(key)
        attempts.append(fits)
        index = choose(fits,rule)
        if index is not None:
            break
    return dict(index=index,attempts=attempts)


def replay(row, old):
    cache = {}
    def read(view):
        if view not in cache:
            obs = base.observe(row["frames"][view],view)
            cache[view] = [base.fit(obs,bay) for bay in base.BAYS]
        return cache[view]

    case = dict(job=row["job"],available=any(x["eligible"] for x in row["truth"]["items"]))
    if case["job"]!=old["job"] or case["available"]!=old["available"]:
        raise ValueError("cohort mismatch")
    for view in VIEWS:
        for rule in RULES:
            d = decide(read,view,rule)
            outcome = base.score(d,row["truth"])
            if view!="top" and rule!="filter":
                key = rule + ("_retry" if view=="retry" else "")
                if old[key]!=dict(**d,outcome=outcome):
                    raise ValueError("alpha.98 parity failed")
            case[f"{view}_{rule}"] = dict(index=d["index"],outcome=outcome,frames=len(d["attempts"]))
    return case


def summarize(cases):
    counts, pairs = {}, {}
    for v in VIEWS:
        for r in RULES:
            key = f"{v}_{r}"
            rows = [c[key] for c in cases]
            counts[key] = dict(correct=sum(x["outcome"]=="correct" for x in rows),
                wrong=sum(x["outcome"] not in ("correct","reject") for x in rows),
                reject=sum(x["outcome"]=="reject" for x in rows),
                missed=sum(c["available"] and c[key]["outcome"]=="reject" for c in cases),
                empty_reject=sum(not c["available"] and c[key]["outcome"]=="reject" for c in cases),
                frames=sum(x["frames"] for x in rows))
    for a,b in PAIRS:
        rows = [(c[a],c[b]) for c in cases]
        pairs[a+"_to_"+b] = dict(
            rescue=sum(x["outcome"]!="correct" and y["outcome"]=="correct" for x,y in rows),
            regress=sum(x["outcome"]=="correct" and y["outcome"]!="correct" for x,y in rows),
            switch=sum(x["index"] is not None and y["index"] is not None and
                       x["index"]!=y["index"] for x,y in rows),
            new_wrong=sum(x["outcome"] in ("correct","reject") and
                          y["outcome"] not in ("correct","reject") for x,y in rows))
    return dict(counts=counts,pairs=pairs)


def analyze(split):
    base.guard(base.ROOT)
    folder = base.ROOT/split
    files = sorted(folder.glob("*.xz"))
    old = json.loads((folder/"summary.json").read_bytes())["cases"]
    source = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files+[folder/"summary.json"]}
    cases = []
    for path, prior, job in zip(files,old,base.jobs(split),strict=True):
        row = json.loads(lzma.decompress(path.read_bytes()))
        if tuple(row["job"])!=job:
            raise ValueError("job mismatch")
        cases.append(replay(row,prior))
    def group(index):
        return {str(key):summarize([c for c in cases if c["job"][index]==key])
                for key in sorted({c["job"][index] for c in cases})}
    return dict(source=source,cases=cases,total=summarize(cases),seeds=group(0),widths=group(1))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("replay","verify"))
    parser.add_argument("--root",type=Path,default=ROOT)
    args = parser.parse_args()
    for split in base.SEEDS:
        data = analyze(split)
        path = args.root/(split+".json")
        if args.action=="replay":
            base.write(path,data)
        elif data!=json.loads(path.read_bytes()):
            raise ValueError("archive drift")
        print(split,data["total"]["pairs"]["retry_rank_to_top_rank"])
