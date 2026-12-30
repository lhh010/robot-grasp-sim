"""Compare local re-simulations to the archive and rerun changed cases via alpha.42."""
import argparse
import json
import lzma
from pathlib import Path

from robot_grasp.so101 import placement_descent as p


FIELDS = ("success","strict","collision","high","released","alarm")


def compare(root,split):
    expected = p.jobs(split)
    def load(folder):
        rows = [x for file in sorted(folder.glob("[0-9][0-9][0-9].xz"))
                for x in json.loads(lzma.decompress(file.read_bytes()))]
        summary = p.summarize(rows,split)
        if p.t.d.c.canonical(summary)!=p.t.d.c.canonical(json.loads((folder/"summary.json").read_bytes())):
            raise ValueError("summary drift")
        return rows,summary
    _,reference = load(p.ROOT/split)
    rows,local = load(root)
    differences = []
    for args,ref,new,row in zip(expected,reference["cases"],local["cases"],rows,strict=True):
        delta = {}
        for mode in p.MODES:
            old,now = ref.get(mode,{}),new.get(mode,{})
            diff = {k:[old.get(k),now.get(k)] for k in FIELDS if old.get(k)!=now.get(k)}
            if diff:
                delta[mode]=diff
        if not delta:
            continue
        baseline = p.t.simulate(args)
        for mode in ("stock","early"):
            if mode in row["results"] and "path_hash" in row["results"][mode]:
                for r in row["results"][mode]["values"].get(p.t.e.KEY,[]):
                    r.pop("pre_place_prefix")
            if p.t.d.c.canonical(row["results"].get(mode))!=p.t.d.c.canonical(baseline["results"].get(mode)):
                raise ValueError(f"alpha.42 parity mismatch: {args}, {mode}")
        differences.append(dict(args=args,archive_to_local=delta,local_baseline_equal=True))
    return dict(split=split,actual=local["actual"],local=local["total"]["totals"],changes=differences)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True,help="directory with dev and holdout reruns")
    parser.add_argument("--out",type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    p.t.f.live.m.write(opt.out/"windows.json",[compare(opt.root/k,k) for k in p.SIZES])
