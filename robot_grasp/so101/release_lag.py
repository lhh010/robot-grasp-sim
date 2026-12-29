"""Post-hoc timing audit of all non-alarm failures in alpha.24 holdout."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path
from unittest.mock import patch

from robot_grasp.so101 import relief_replication as r

ROOT = Path("experiments/relief_replication/holdout")


class Observer(r.t.Observer):
    def measure_grip(self,obs,paths,mode):
        self.lag_samples = []
        result = super().measure_grip(obs,paths,mode)
        result["lag"] = self.lag_samples
        return result

    def contact_sample(self,phase):
        force,desk,bad = super().contact_sample(phase)
        if phase in ("release","retreat") and self.steps>=self.planned["release"]:
            self.lag_samples.append([self.steps-self.planned["release"],self.separation(),float(sum(force))])
        return force,desk,bad


def audit(samples):
    if [x[0] for x in samples]!=list(range(461)):
        raise ValueError("incomplete retreat")
    ok = [r.amp.f.p.pick.separated(distance,load) for _,distance,load in samples]
    if ok[0]:
        raise ValueError("changed release verdict")
    last_bad = max(i for i,v in enumerate(ok) if not v)
    return dict(first_ms=2*ok.index(True) if any(ok) else None,
                sustained_ms=2*(last_bad+1) if ok[-1] else None,
                gap_fail=samples[0][1]<=.001,load_fail=samples[0][2]>=.01)


def selected():
    for i,args in enumerate(r.jobs("holdout")):
        row = json.loads(lzma.decompress((ROOT/f"{i:03}.json.xz").read_bytes()))
        r.check(row,args)
        if row["runs"]:
            a = row["runs"][0]
            if not a["released"] and a["intervention"]["abort"] is None:
                yield row


def replay(row):
    with patch.object(r.amp,"Trial",Observer):
        new = r.amp.simulate(tuple(row["args"]))
    a,b,c = [x.pop("lag") for x in new["runs"]]
    if a!=b or a!=c or r.amp.c.canonical(new)!=r.amp.c.canonical(row):
        raise ValueError("replay changed execution")
    return dict(args=row["args"],samples=a,collision=row["runs"][0]["collision"],
                trajectory=row["runs"][0]["trajectory"])


def summarize(rows):
    report = []
    for row,source in zip(rows,selected(),strict=True):
        a = source["runs"][0]
        if (row["args"]!=source["args"] or row["trajectory"]!=a["trajectory"]
                or row["collision"]!=a["collision"] or row["samples"][-1][1]!=a["gap"]):
            raise ValueError("archive mismatch")
        report.append(dict(args=row["args"],collision=a["collision"],**audit(row["samples"])))
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--read",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.read:
        rows = json.loads(lzma.decompress(args.read.read_bytes()))
    else:
        with ProcessPoolExecutor(5) as pool:
            rows = list(pool.map(replay,selected()))
        (args.out/"lag.json.xz").write_bytes(lzma.compress(r.amp.c.canonical(rows)))
    r.amp.f.live.m.write(args.out/"lag.json",summarize(rows))
