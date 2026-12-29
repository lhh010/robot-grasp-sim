"""Historical counterfactual only. Hold the final release target during retreat."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import lzma
from pathlib import Path
from unittest.mock import patch

import numpy as np

from robot_grasp.so101 import release_lag as lag

amp = lag.r.amp


class Hold(lag.Observer):
    def execute(self,paths):
        seq = dict(paths)
        seq["retreat"] = np.tile(seq["release"][-1],(len(seq["retreat"]),1))
        return super().execute(list(seq.items()))

    def contact_sample(self,phase):
        sample = super().contact_sample(phase)
        if self.steps==self.planned["release"]:
            self.prefix = self.withdraw_prefix.hexdigest()
        return sample

    def measure_grip(self,obs,paths,mode):
        result = super().measure_grip(obs,paths,mode)
        result["before_retreat"] = self.prefix
        return result


class Reference(Hold):
    def execute(self,paths):
        return lag.Observer.execute(self,paths)


def run(row):
    # Only stock control, all selected scenes have no carry alarm.
    pair = []
    for trial in (Reference,Hold):
        with patch.object(amp,"Trial",trial), patch.object(amp,"MODES",("stock",)):
            x = amp.simulate(tuple(row["args"]))["runs"][0]
        if not pair:
            clean = {k:v for k,v in x.items() if k not in ("before_retreat","lag")}
            if amp.c.canonical(clean)!=amp.c.canonical(row["runs"][0]):
                raise ValueError("original diverged")
        pair.append(x)
    return dict(args=row["args"],runs=pair)


def check(rows):
    result = []
    for source,row in zip(lag.selected(),rows,strict=True):
        a,b = row["runs"]
        if (source["args"]!=row["args"] or source["runs"][0]["trajectory"]!=a["trajectory"]
                or a["before_retreat"]!=b["before_retreat"] or a["lag"][0]!=b["lag"][0]
                or a["trajectory"]==b["trajectory"] or any(x["released"] or
                x["intervention"]["abort"] is not None for x in (a,b))):
            raise ValueError("bad counterfactual")
        result.append(dict(args=row["args"],pair=[dict(**lag.audit(x["lag"]),
            gap_mm=1000*x["gap"],collision=x["collision"]) for x in (a,b)]))
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--read",type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.read:
        rows = json.loads(lzma.decompress(args.read.read_bytes()))
    else:
        with ProcessPoolExecutor(5) as pool:
            rows = list(pool.map(run,lag.selected()))
    summary = check(rows)
    if not args.read:
        (args.out/"hold.json.xz").write_bytes(lzma.compress(amp.c.canonical(rows)))
    amp.f.live.m.write(args.out/"hold.json",summary)
